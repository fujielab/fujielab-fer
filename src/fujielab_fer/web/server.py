"""Web UI のデモのサーバー（FastAPI ＋ WebSocket）。

ブラウザがカメラの映像を自分で表示し、JPEG のフレームを WebSocket で送る → サーバーは表情などの結果（JSON）だけを
返す → ブラウザが映像の上に重ねて描く。映像はカメラの fps のまま滑らかに動き、結果は推論の速さで更新される。
ブラウザは結果が返るまで次のフレームを送らない（常に 1 枚だけ送る）ので、処理が遅くても遅延が溜まらない。

    uv sync --extra web
    uv run fujielab-fer-web                     # http://localhost:8000
    # 別の PC のブラウザから: ssh -L 8000:localhost:8000 silver1 して http://localhost:8000 を開く
    uv run fujielab-fer-web --host 0.0.0.0 --ssl   # LAN から直接（カメラには HTTPS が要るので自己署名の証明書）

プロトコル:
- ブラウザ → サーバー（binary）: フレームの番号（uint32、little endian）＋ JPEG
- ブラウザ → サーバー（text）: ``{"type": "config", "detect_interval": 1, "smoothing": 0.5, "mesh": true}``
- サーバー → ブラウザ（text）: ``{"type": "hello", ...}``（接続したとき）・``{"type": "result", "id", "w", "h", "faces",
  "timings", "codec"}``

動画の入力: カメラの代わりに、研究室のコーパス（MHHS・Tabidachi・Seamless）の対話の動画をブラウザで再生し、同じように
送る（``samples.py``。サーバーが裏でブラウザ向けに変換しておく。``/api/samples``・``/samples/<id>.mp4``）。

``--codec <run の dir>`` を付けると、(4b) のトークナイザで「符号化 → 復号」した結果も返す（選んだ顔の (1) の特徴を
25 Hz にそろえ、2 フレームごとにトークンにして復号する。``codec``: ``{"frames": [{"i", "valid", "orig", "rec"}],
"codes": [[n_q 個] ...]}``）。ブラウザは元と復号を並べて描き、トークンを帯で描く。設定 ``{"type": "config",
"codec_nq": 4, "select": <顔の id>}`` で、使うコードブックの数・追う顔を変える。
"""

# FastAPI は型注釈で引数の種類を決める。関数の中で import した WebSocket を解決できるよう、
# from __future__ import annotations は使わない
import argparse
import asyncio
import json
import os
import socket
import struct
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ..engine import AU_NAMES, EMOTION_NAMES

STATIC = Path(__file__).parent / "static"


def _face_payload(f, mesh: bool) -> dict:
    d = {
        "box": [round(float(v), 1) for v in f.box], "score": round(float(f.score), 3), "id": f.track_id,
        "detected": f.detected, "emotion": [round(float(v), 4) for v in f.emotion_probs],
        "va": [round(float(f.valence), 4), round(float(f.arousal), 4)],
        "au": [round(float(v), 4) for v in f.au_probs],
        "gaze": [round(float(v), 4) for v in f.gaze], "pose": [round(float(v), 4) for v in f.head_pose],
        "nose": [round(float(v), 1) for v in f.mesh[1, :2]],
    }
    if mesh:
        d["mesh"] = np.round(f.mesh[:, :2]).astype(int).ravel().tolist()
    return d


def _codec_frames(fs_frames, outs, norm, offsets):
    """FeatureFrame と CodecStream の出力 → ブラウザへ送るフレームのリスト。復元は基準を足し戻して元の尺度にする。"""
    from ..stream import paraling_to_dict

    def rnd(d):
        return {k: [round(float(x), 3) for x in v] for k, v in d.items()}

    res = []
    for fr, rec in outs:
        res.append({"i": fr.index, "valid": fr.valid,
                    "orig": rnd(paraling_to_dict(norm.inverse(fr.z_norm))) if fr.valid else None,
                    "rec": rnd(paraling_to_dict(norm.inverse(rec + offsets.get(fr.index, 0.0))))})
    return res


def create_app(fer, workers: int = 2, codec=None, samples=None):
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="fujielab-fer web demo")
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fer")
    info = {"device": fer.device, "det_backend": fer.detector.backend, "det_size": fer.detector.det_size,
            "emotions": EMOTION_NAMES, "aus": AU_NAMES, "compile": bool(fer.engine._net is not fer.engine.model)}
    if fer.device.startswith("cuda"):
        import torch

        info["gpu"] = torch.cuda.get_device_name(fer.device)
    if codec is not None:
        from .._pyfeat_v2 import BLENDSHAPE_NAMES

        ci = codec.info
        info["codec"] = {"model": ci["model"], "n_q": ci["n_q"], "K": ci["K"], "baseline_tau": ci["baseline_tau"],
                         "step": ci["step"], "adv": ci["adv"], "name": ci.get("name") or Path(ci["path"]).parent.name,
                         "blendshapes": list(BLENDSHAPE_NAMES)}

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    # 動画の入力（samples.py）: 一覧・変換の開始・変換した動画（Range に対応した FileResponse）
    @app.get("/api/samples")
    async def sample_list():
        return {"samples": samples.listing() if samples else []}

    @app.post("/api/samples/{sid}/prepare")
    async def sample_prepare(sid: str):
        from fastapi import HTTPException

        if samples is None or sid not in samples.items:
            raise HTTPException(404)
        return {"id": sid, "state": samples.prepare(sid)}

    @app.get("/samples/{sid}.mp4")
    async def sample_file(sid: str):
        from fastapi import HTTPException

        if samples is None or sid not in samples.items or samples.state.get(sid) != "ready":
            raise HTTPException(404)
        return FileResponse(samples.path(sid), media_type="video/mp4")

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        sess = fer.session(box_smoothing=0.5, output_smoothing=0.5)
        opts = {"mesh": True, "nq": None, "select": None}
        if codec is not None:
            from ..stream import CodecStream, FaceFeatureStream

            fs = FaceFeatureStream(codec.info["model"], baseline_tau=codec.info["baseline_tau"])
            cs = CodecStream(codec.net, codec.info, codec.device, codec.context)
            pending = []                  # トークンを待っているフレーム（FeatureFrame）
        loop = asyncio.get_running_loop()
        await ws.send_text(json.dumps({"type": "hello", **info}))

        def process(buf: bytes):
            t0 = time.perf_counter()
            img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return None
            t1 = time.perf_counter()
            faces = sess(img)
            t = dict(sess.timings)
            t["decode"] = (t1 - t0) * 1000
            cod = None
            if codec is not None:
                t2 = time.perf_counter()
                face = next((f for f in faces if f.track_id == opts["select"]), None)
                if face is None and faces:
                    face = max(faces, key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]))
                outs, codes = [], []
                for fr in fs.push(time.monotonic(), face):
                    pending.append(fr)
                    o = cs.push(fr.z, fr.valid, opts["nq"])
                    if o is not None:
                        pair, pending[:] = pending[-2:], []
                        outs += list(zip(pair, o["rec"]))
                        codes.append(o["codes"])
                offsets = {fr.index: fr.z_norm - fr.z for fr, _ in outs if fr.valid}
                cod = {"frames": _codec_frames(fs, outs, fs.norm, offsets), "codes": codes}
                t["codec"] = (time.perf_counter() - t2) * 1000
            t["server"] = (time.perf_counter() - t0) * 1000
            return img.shape, [_face_payload(f, opts["mesh"]) for f in faces], t, cod

        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("text") is not None:
                    c = json.loads(msg["text"])
                    if c.get("type") == "config":
                        if "detect_interval" in c:
                            sess.detect_interval = max(1, int(c["detect_interval"]))
                        if "smoothing" in c:
                            a = float(c["smoothing"])
                            sess.box_smoothing = sess.output_smoothing = a if 0 < a < 1 else 0.0
                        if "mesh" in c:
                            opts["mesh"] = bool(c["mesh"])
                        if "codec_nq" in c:
                            opts["nq"] = int(c["codec_nq"]) or None
                        if "select" in c:
                            opts["select"] = c["select"]
                    elif c.get("type") == "reset":
                        sess.reset()
                        if codec is not None:
                            fs.reset()
                            cs.reset()
                            pending.clear()
                    continue
                data = msg.get("bytes")
                if not data or len(data) < 5:
                    continue
                fid = struct.unpack("<I", data[:4])[0]
                r = await loop.run_in_executor(pool, process, data[4:])
                if r is None:
                    await ws.send_text(json.dumps({"type": "error", "id": fid, "message": "JPEG を読めません"}))
                    continue
                shape, faces, t, cod = r
                msg = {"type": "result", "id": fid, "w": shape[1], "h": shape[0], "faces": faces,
                       "timings": {k: round(v, 2) for k, v in t.items()}}
                if cod is not None:
                    msg["codec"] = cod
                await ws.send_text(json.dumps(msg, separators=(",", ":")))
        except WebSocketDisconnect:
            pass

    return app


def self_signed_cert(host_names: list[str]) -> tuple[str, str]:
    """自己署名の証明書（openssl の CLI で作る）。LAN の別の PC からカメラを使うには HTTPS が要るため。"""
    d = Path(os.environ.get("FUJIELAB_FER_CACHE", Path.home() / ".cache" / "fujielab_fer")) / "web"
    d.mkdir(parents=True, exist_ok=True)
    cert, key = d / "cert.pem", d / "key.pem"
    if not cert.exists():
        san = ",".join([f"DNS:{h}" for h in host_names] + ["IP:127.0.0.1"])
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "3650",
                        "-keyout", str(key), "-out", str(cert), "-subj", f"/CN={host_names[0]}",
                        "-addext", f"subjectAltName={san}"], check=True, capture_output=True)
    return str(cert), str(key)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 にすると LAN から（そのときは --ssl も）")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ssl", action="store_true", help="自己署名の証明書で HTTPS にする")
    ap.add_argument("--certfile", default=None)
    ap.add_argument("--keyfile", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--det-backend", default="auto", choices=["auto", "tensorrt", "cuda", "cpu"])
    ap.add_argument("--max-faces", type=int, default=0)
    ap.add_argument("--weights", default=None, help="表情のモデルの重み（省略時は py-feat v28。蒸留した生徒の safetensors も可）")
    ap.add_argument("--no-compile", action="store_true", help="torch.compile を使わない（起動が速い）")
    ap.add_argument("--samples-per", type=int, default=3,
                    help="動画の入力: コーパス（MHHS 人同士・人とシステム、Tabidachi、Seamless）ごとの本数（0 で無し）")
    ap.add_argument("--sample-start", type=float, default=60.0, help="動画の入力: 元の動画の何秒目から")
    ap.add_argument("--sample-duration", type=float, default=180.0, help="動画の入力: 何秒分（繰り返し再生する）")
    ap.add_argument("--codec", default=None,
                    help="(4b) のトークナイザ（train_seq.py の run の dir か last.pt）。符号化 → 復号の結果も表示する")
    a = ap.parse_args(argv)

    import uvicorn

    from ..recognizer import FaceExpressionRecognizer

    print("[fujielab-fer-web] モデルの準備中（torch.compile は初回に 1 分ほど）...", flush=True)
    fer = FaceExpressionRecognizer(weights=a.weights, device=a.device, det_size=a.det_size, det_backend=a.det_backend,
                                   max_faces=a.max_faces, compile=not a.no_compile)
    codec = None
    if a.codec:
        from ..stream import CodecStream

        codec = CodecStream.load(a.codec, device=fer.device)
        print(f"[fujielab-fer-web] トークナイザ: {a.codec}（土台 {codec.info['model']}、n_q {codec.info['n_q']}、"
              f"基準の引き算 {codec.info['baseline_tau']}）", flush=True)
        if (codec.info["model"] == "t") != (a.weights is None):
            print("  注意: トークナイザを学習した土台のモデルと、--weights のモデルが違う（t = 省略、n = nano）", flush=True)
    samples = None
    if a.samples_per > 0:
        from .samples import SampleStore

        cache = Path(os.environ.get("FUJIELAB_FER_CACHE", Path.home() / ".cache" / "fujielab_fer")) / "web" / "samples"
        samples = SampleStore(cache, a.samples_per, a.sample_start, a.sample_duration)
        samples.prepare_all()                 # 裏で変換しておく（済んだものは作り直さない）
        print(f"[fujielab-fer-web] 動画の入力: {len(samples.items)} 本（{cache}）", flush=True)
    app = create_app(fer, codec=codec, samples=samples)
    ssl = {}
    if a.ssl or a.certfile:
        cert, key = (a.certfile, a.keyfile) if a.certfile else self_signed_cert([socket.gethostname(), "localhost"])
        ssl = {"ssl_certfile": cert, "ssl_keyfile": key}
    scheme = "https" if ssl else "http"
    host = "localhost" if a.host in ("127.0.0.1", "0.0.0.0") else a.host
    print(f"[fujielab-fer-web] 準備完了（{fer.device}、検出 {fer.detector.backend} {a.det_size}）", flush=True)
    print(f"  ブラウザで {scheme}://{host}:{a.port} を開く", flush=True)
    if a.host == "127.0.0.1":
        print(f"  別の PC からは: ssh -L {a.port}:localhost:{a.port} {socket.gethostname()} → "
              f"http://localhost:{a.port}", flush=True)
    elif not ssl:
        print("  注意: HTTP では localhost 以外からカメラを使えない（ブラウザの制限）。--ssl を付ける", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning", ws_max_size=16 * 1024 * 1024, **ssl)


if __name__ == "__main__":
    main()
