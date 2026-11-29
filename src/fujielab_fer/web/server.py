"""Web UI demo server (FastAPI + WebSocket).

The browser shows the camera video itself and sends JPEG frames over a WebSocket; the server returns only the results
(expressions etc., as JSON) and the browser draws them over the video. The video stays smooth at the camera's frame
rate while the results update at the inference rate. The browser does not send the next frame until the result comes
back (one frame in flight; ``--inflight 2`` for a remote server), so latency does not pile up even when processing is slow.

    uv sync --extra web
    uv run fujielab-fer-web                     # http://localhost:8000
    # from a browser on another PC: ssh -L 8000:localhost:8000 <server>, then open http://localhost:8000
    uv run fujielab-fer-web --host 0.0.0.0 --ssl   # directly from the LAN (the camera needs HTTPS: self-signed cert)

Protocol (version ``PROTOCOL``; full description in docs/ws_protocol.md):
- browser -> server (binary): frame number (uint32, little endian) + JPEG
- browser -> server (text): ``{"type": "config", "detect_interval": 1, "smoothing": 0.5, "mesh": true}``
- server -> browser (text): ``{"type": "hello", "service", "version", "protocol", ...}`` (on connect),
  ``{"type": "result", "id", "w", "h", "faces", "timings", "codec"}``
- ``GET /health``: ``{"ok": true, "service": "fujielab-fer", "version", "protocol", ...}`` for clients that check the
  server before connecting

Video input: instead of the camera, the browser can play dialogue videos from the lab's corpora (MHHS, Tabidachi,
Seamless) and send them the same way (``samples.py``; the server converts them for the browser in the background;
``/api/samples``, ``/samples/<id>.mp4``).

With ``--codec <run dir>``, the server also returns the result of encoding -> decoding with the (4b) tokenizer (the
selected face's (1) features are aligned to 25 Hz, tokenized every 2 frames and decoded; ``codec``: ``{"frames":
[{"i", "valid", "orig", "rec"}], "codes": [[n_q values] ...]}``). The browser draws the original and the decoded
features side by side, and the tokens as a strip. The config ``{"type": "config", "codec_nq": 4, "select": <face id>}``
changes the number of codebooks used and the face to follow; ``{"type": "config", "codec": false}`` switches the
tokenizer off (``--codec-off`` starts with it off).
"""

# FastAPI decides parameter kinds from type annotations. Do not use `from __future__ import annotations`, so that the
# WebSocket imported inside a function can be resolved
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
SERVICE = "fujielab-fer"
# Version of the /ws protocol (docs/ws_protocol.md). Bump it on any change that clients must follow (message shape,
# keys or their meaning); adding new keys that clients may ignore does not need a bump.
PROTOCOL = "1"


def server_version() -> dict:
    """Package version, plus ``git describe --always --dirty`` when running from a git checkout."""
    from .. import __version__

    git = None
    repo = Path(__file__).resolve().parents[3]       # src layout: <repo>/src/fujielab_fer/web/server.py
    pyproject = repo / "pyproject.toml"
    # only for our own checkout (an installed copy may sit inside some other git repository, e.g. a venv)
    if pyproject.exists() and 'name = "fujielab-fer"' in pyproject.read_text() and (repo / ".git").exists():
        try:
            git = subprocess.run(["git", "-C", str(repo), "describe", "--always", "--dirty"], check=False,
                                 capture_output=True, text=True, timeout=5).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            pass
    return {"version": f"{__version__}+{git}" if git else __version__, "package_version": __version__, "git": git}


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
    """FeatureFrame and CodecStream outputs -> list of frames for the browser. The reconstruction gets the baseline
    added back so it is on the original scale."""
    from ..stream import paraling_to_dict

    def rnd(d):
        return {k: [round(float(x), 3) for x in v] for k, v in d.items()}

    res = []
    for fr, rec in outs:
        res.append({"i": fr.index, "valid": fr.valid,
                    "orig": rnd(paraling_to_dict(norm.inverse(fr.z_norm))) if fr.valid else None,
                    "rec": rnd(paraling_to_dict(norm.inverse(rec + offsets.get(fr.index, 0.0))))})
    return res


def create_app(fer, workers: int = 2, codec=None, samples=None, notice: bool = False, inflight: int = 1,
               codec_on: bool = True, view: str = "live"):
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="fujielab-fer web demo")
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fer")
    ident = {"service": SERVICE, **server_version(), "protocol": PROTOCOL}
    info = {**ident, "device": fer.device, "det_backend": fer.detector.backend, "det_size": fer.detector.det_size,
            "emotions": EMOTION_NAMES, "aus": AU_NAMES, "compile": bool(fer.engine._net is not fer.engine.model),
            "notice": notice, "inflight": inflight, "view": view}
    if fer.device.startswith("cuda"):
        import torch

        info["gpu"] = torch.cuda.get_device_name(fer.device)
    if codec is not None:
        from .._pyfeat_v2 import BLENDSHAPE_NAMES

        ci = codec.info
        info["codec"] = {"model": ci["model"], "n_q": ci["n_q"], "K": ci["K"], "baseline_tau": ci["baseline_tau"],
                         "step": ci["step"], "adv": ci["adv"], "name": ci.get("name") or Path(ci["path"]).parent.name,
                         "blendshapes": list(BLENDSHAPE_NAMES), "on": codec_on}

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    # liveness and versions, for clients that check the server before connecting (no model call)
    @app.get("/health")
    async def health():
        return {"ok": True, **ident, "device": fer.device, "det_backend": fer.detector.backend,
                "det_size": fer.detector.det_size, "codec": codec is not None}

    # page settings that are needed before connecting (the notice is shown as soon as the page opens)
    @app.get("/api/info")
    async def page_info():
        return {"notice": notice, "view": view}

    # video input (samples.py): list, start conversion, converted video (FileResponse supports Range)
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
        opts = {"mesh": True, "nq": None, "select": None, "codec": codec_on}
        if codec is not None:
            from ..stream import CodecStream, FaceFeatureStream

            fs = FaceFeatureStream(codec.info["model"], baseline_tau=codec.info["baseline_tau"])
            cs = CodecStream(codec.net, codec.info, codec.device, codec.context)
            pending = []                  # frames (FeatureFrame) waiting for a token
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
            if codec is not None and opts["codec"]:
                t2 = time.perf_counter()
                face = next((f for f in faces if f.track_id == opts["select"]), None)
                if face is None and faces:
                    face = max(faces, key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]))
                outs, codes = [], []
                new = fs.push(time.monotonic(), face)
                pending.extend(new)
                toks = cs.push_many([fr.z for fr in new], [fr.valid for fr in new], opts["nq"])
                if toks:                          # the last 2 * len(toks) finalized frames, in order
                    n_done = len(pending) - len(pending) % 2
                    done, pending[:] = pending[n_done - 2 * len(toks):n_done], pending[n_done:]
                    for j, o in enumerate(toks):
                        outs += list(zip(done[2 * j:2 * j + 2], o["rec"]))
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
                        if "codec" in c and codec is not None and bool(c["codec"]) != opts["codec"]:
                            opts["codec"] = bool(c["codec"])
                            fs.reset()                # start the 25 Hz stream and the tokens afresh
                            cs.reset()
                            pending.clear()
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
                    await ws.send_text(json.dumps({"type": "error", "id": fid, "message": "cannot decode JPEG"}))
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
    """Self-signed certificate (made with the openssl CLI). Using the camera from another PC on the LAN needs HTTPS."""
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
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept connections from the LAN (then also use --ssl)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ssl", action="store_true", help="serve HTTPS with a self-signed certificate")
    ap.add_argument("--certfile", default=None)
    ap.add_argument("--keyfile", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--det-backend", default="auto", choices=["auto", "tensorrt", "cuda", "cpu"])
    ap.add_argument("--max-faces", type=int, default=0)
    ap.add_argument("--weights", default=None, help="expression model weights (default: py-feat v28; a distilled student's safetensors also works)")
    ap.add_argument("--no-compile", action="store_true", help="do not use torch.compile (faster startup)")
    ap.add_argument("--samples-per", type=int, default=3,
                    help="video input: number of videos per corpus (MHHS human-human / human-system, Tabidachi, "
                         "Seamless; 0 = none)")
    ap.add_argument("--sample-start", type=float, default=60.0, help="video input: start time in the source video (s)")
    ap.add_argument("--sample-duration", type=float, default=180.0, help="video input: duration (s; played in a loop)")
    ap.add_argument("--codec", default=None,
                    help="(4b) tokenizer (a train_seq.py run dir or last.pt); also shows the encode -> decode result")
    ap.add_argument("--codec-off", action="store_true",
                    help="with --codec: start with the tokenizer switched off (the user can switch it on in the UI)")
    ap.add_argument("--view", default="live", choices=["live", "sync"],
                    help="initial view: live = the camera video with the latest results over it; sync = the analyzed "
                         "frame with its own results (no misalignment; for a slow or remote server)")
    ap.add_argument("--public-notice", action="store_true",
                    help="show a notice for a public demo (frames are not stored; non-commercial research only)")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    ap.add_argument("--inflight", type=int, default=1,
                    help="frames the browser may have in flight (2 hides the network round trip of a remote server)")
    a = ap.parse_args(argv)

    import uvicorn

    from ..recognizer import FaceExpressionRecognizer

    if a.threads > 0:
        import torch

        torch.set_num_threads(a.threads)

    print("[fujielab-fer-web] preparing the models (torch.compile takes about 1 min the first time)...", flush=True)
    fer = FaceExpressionRecognizer(weights=a.weights, device=a.device, det_size=a.det_size, det_backend=a.det_backend,
                                   max_faces=a.max_faces, compile=not a.no_compile)
    codec = None
    if a.codec:
        from ..stream import CodecStream

        codec = CodecStream.load(a.codec, device=fer.device)
        print(f"[fujielab-fer-web] tokenizer: {a.codec} (base {codec.info['model']}, n_q {codec.info['n_q']}, "
              f"baseline subtraction {codec.info['baseline_tau']})", flush=True)
        if (codec.info["model"] == "t") != (a.weights is None):
            print("  warning: the tokenizer was trained on a different base model than --weights (t = default, n = nano)", flush=True)
    samples = None
    if a.samples_per > 0:
        from .samples import SampleStore

        cache = Path(os.environ.get("FUJIELAB_FER_CACHE", Path.home() / ".cache" / "fujielab_fer")) / "web" / "samples"
        samples = SampleStore(cache, a.samples_per, a.sample_start, a.sample_duration)
        samples.prepare_all()                 # convert in the background (finished ones are not rebuilt)
        print(f"[fujielab-fer-web] video input: {len(samples.items)} videos ({cache})", flush=True)
    app = create_app(fer, codec=codec, samples=samples, notice=a.public_notice, inflight=a.inflight,
                     codec_on=not a.codec_off, view=a.view)
    ssl = {}
    if a.ssl or a.certfile:
        cert, key = (a.certfile, a.keyfile) if a.certfile else self_signed_cert([socket.gethostname(), "localhost"])
        ssl = {"ssl_certfile": cert, "ssl_keyfile": key}
    scheme = "https" if ssl else "http"
    host = "localhost" if a.host in ("127.0.0.1", "0.0.0.0") else a.host
    print(f"[fujielab-fer-web] ready ({fer.device}, detector {fer.detector.backend} {a.det_size})", flush=True)
    print(f"  open {scheme}://{host}:{a.port} in a browser", flush=True)
    if a.host == "127.0.0.1":
        print(f"  from another PC: ssh -L {a.port}:localhost:{a.port} {socket.gethostname()} -> "
              f"http://localhost:{a.port}", flush=True)
    elif not ssl:
        print("  warning: over HTTP the camera only works on localhost (browser restriction); add --ssl", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning", ws_max_size=16 * 1024 * 1024, **ssl)


if __name__ == "__main__":
    main()
