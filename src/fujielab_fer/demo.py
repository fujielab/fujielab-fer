"""ライブデモ: カメラ（または動画）の顔に、表情・valence/arousal・AU・視線・頭部姿勢を重ねて表示する。

    uv run fujielab-fer-demo                       # カメラ 0
    uv run fujielab-fer-demo --source video.mp4 --out out.mp4 --no-window
    uv run fujielab-fer-demo --det-size 320 --detect-interval 3   # さらに速く

キー: q / Esc = 終了、m = メッシュの表示の切り替え、a = AU の表示の切り替え、s = 平滑化の切り替え
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time

import cv2
import numpy as np

from .engine import AU_NAMES, EMOTION_NAMES

EMO_COLORS = {  # BGR
    "neutral": (200, 200, 200), "happy": (0, 215, 255), "sad": (255, 128, 0), "surprise": (255, 0, 255),
    "fear": (160, 0, 160), "disgust": (0, 160, 0), "anger": (0, 0, 255),
}


class LatestFrameReader:
    """カメラから別のスレッドで読み続け、常に最新のフレームだけを渡す（処理が遅れても遅延が溜まらない）。"""

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self.frame, self.ok, self.seq = None, True, 0
        self.cond = threading.Condition()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while self.ok:
            ok, f = self.cap.read()
            with self.cond:
                self.ok, self.frame = ok, f
                self.seq += 1
                self.cond.notify_all()

    def read(self, last_seq: int):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq or not self.ok, timeout=1.0)
            return self.ok, self.frame, self.seq


def draw(frame, faces, show_mesh=True, show_au=True, fps=None, timings=None):
    w = frame.shape[1]
    for f in faces:
        lab = f.emotion_label
        col = EMO_COLORS.get(lab, (255, 255, 255))
        x1, y1, x2, y2 = map(int, f.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2 if f.detected else 1)
        if show_mesh:
            for x, y in f.mesh[::3, :2].astype(int):
                cv2.circle(frame, (x, y), 1, (0, 255, 128), -1)
        # 視線（鼻先から）
        nose = f.mesh[1, :2]
        pitch, yaw = f.gaze
        L = (x2 - x1) * 0.8
        tip = nose + L * np.array([-np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
        cv2.arrowedLine(frame, tuple(nose.astype(int)), tuple(tip.astype(int)), (0, 128, 255), 2, tipLength=0.2)
        # 表情の棒グラフ
        bx = x2 + 6 if x2 + 170 < w else max(0, x1 - 170)
        by = max(0, y1)
        for k, (name, p) in enumerate(zip(EMOTION_NAMES, f.emotion_probs)):
            yy = by + 16 * k
            cv2.rectangle(frame, (bx + 62, yy + 3), (bx + 62 + int(100 * p), yy + 14), EMO_COLORS[name], -1)
            cv2.putText(frame, name, (bx, yy + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        yy = by + 16 * len(EMOTION_NAMES) + 14
        hp = np.degrees(f.head_pose)
        cv2.putText(frame, f"V {f.valence:+.2f}  A {f.arousal:+.2f}", (bx, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"pose p{hp[0]:+.0f} r{hp[1]:+.0f} y{hp[2]:+.0f}", (bx, yy + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        if show_au:
            yy += 32
            for k, (name, p) in enumerate(zip(AU_NAMES, f.au_probs)):
                cx, cy = bx + (k % 2) * 82, yy + 14 * (k // 2)
                c = (0, 255, 0) if p >= 0.5 else (140, 140, 140)
                cv2.putText(frame, f"{name} {p:.2f}", (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.38, c, 1, cv2.LINE_AA)
        cv2.putText(frame, f"#{f.track_id} {lab}", (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2,
                    cv2.LINE_AA)
    if fps is not None:
        s = f"{fps:5.1f} fps"
        if timings:
            s += "  " + " ".join(f"{k} {v:.1f}ms" for k, v in timings.items())
        cv2.putText(frame, s, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, s, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="カメラの番号・動画のファイル・URL（既定 0）")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--device", default=None)
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--det-backend", default="auto", choices=["auto", "tensorrt", "cuda", "cpu"])
    ap.add_argument("--detect-interval", type=int, default=1)
    ap.add_argument("--max-faces", type=int, default=0)
    ap.add_argument("--smoothing", type=float, default=0.5, help="出力・枠の EMA の係数（今のフレームの重み、1 = なし）")
    ap.add_argument("--weights", default=None, help="表情のモデルの重み（省略時は py-feat v28。蒸留した生徒の safetensors も可）")
    ap.add_argument("--no-compile", action="store_true", help="torch.compile を使わない（起動が速い）")
    ap.add_argument("--no-gaze", action="store_true")
    ap.add_argument("--out", default=None, help="描画した動画の保存先")
    ap.add_argument("--jsonl", default=None, help="結果を 1 フレーム 1 行の JSON で保存")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args(argv)

    from .recognizer import FaceExpressionRecognizer

    src = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(src)
    is_cam = isinstance(src, int)
    if is_cam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        sys.exit(f"開けません: {a.source}")

    print("[fujielab-fer] モデルの準備中（torch.compile は初回に 1 分ほどかかります）...", flush=True)
    sm = a.smoothing if a.smoothing < 1 else 0.0
    fer = FaceExpressionRecognizer(weights=a.weights, device=a.device, det_size=a.det_size, det_backend=a.det_backend,
                                   detect_interval=a.detect_interval, max_faces=a.max_faces, box_smoothing=sm,
                                   output_smoothing=sm, compile=not a.no_compile, with_gaze=not a.no_gaze)
    print(f"[fujielab-fer] 準備完了（検出: {fer.detector.backend}）", flush=True)

    reader = LatestFrameReader(cap) if is_cam else None
    writer, jf = None, open(a.jsonl, "w") if a.jsonl else None
    show_mesh, show_au, smooth_on = True, True, True
    seq, n, fps, t_last = 0, 0, None, time.perf_counter()
    try:
        while True:
            if reader:
                ok, frame, seq = reader.read(seq)
            else:
                ok, frame = cap.read()
            if not ok or frame is None:
                break
            faces = fer(frame)
            if jf:
                jf.write(json.dumps({"frame": n, "time": time.time(), "faces": [f.to_dict() for f in faces]},
                                    ensure_ascii=False) + "\n")
            now = time.perf_counter()
            inst = 1.0 / max(now - t_last, 1e-6)
            fps = inst if fps is None else 0.9 * fps + 0.1 * inst
            t_last = now
            if not a.no_window or a.out:
                vis = draw(frame.copy(), faces, show_mesh, show_au, fps, fer.timings)
            if a.out:
                if writer is None:
                    rate = cap.get(cv2.CAP_PROP_FPS) or 30
                    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), rate, vis.shape[1::-1])
                writer.write(vis)
            if not a.no_window:
                cv2.imshow("fujielab-fer", vis)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord("m"):
                    show_mesh = not show_mesh
                if k == ord("a"):
                    show_au = not show_au
                if k == ord("s"):
                    smooth_on = not smooth_on
                    fer.output_smoothing = fer.box_smoothing = sm if smooth_on else 0.0
            elif n % 30 == 0:
                print(f"frame {n}: {fps:5.1f} fps  " + " ".join(f"{k} {v:.1f}ms" for k, v in fer.timings.items())
                      + f"  faces {len(faces)}", flush=True)
            n += 1
            if a.max_frames and n >= a.max_frames:
                break
    finally:
        if reader:
            reader.ok = False
        cap.release()
        if writer:
            writer.release()
        if jf:
            jf.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
