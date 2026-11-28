"""Live demo: overlay expression, valence/arousal, AUs, gaze and head pose on faces from a camera (or video).

    uv run fujielab-fer-demo                       # camera 0
    uv run fujielab-fer-demo --source video.mp4 --out out.mp4 --no-window
    uv run fujielab-fer-demo --det-size 320 --detect-interval 3   # even faster

Keys: q / Esc = quit, m = toggle mesh, a = toggle AU display, s = toggle smoothing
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
    """Read the camera in a separate thread and always hand over only the latest frame (no latency buildup on lag)."""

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
        # gaze (from the nose tip)
        nose = f.mesh[1, :2]
        pitch, yaw = f.gaze
        L = (x2 - x1) * 0.8
        tip = nose + L * np.array([-np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
        cv2.arrowedLine(frame, tuple(nose.astype(int)), tuple(tip.astype(int)), (0, 128, 255), 2, tipLength=0.2)
        # expression bar chart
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
    ap.add_argument("--source", default="0", help="camera index, video file or URL (default 0)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--device", default=None)
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--det-backend", default="auto", choices=["auto", "tensorrt", "cuda", "cpu"])
    ap.add_argument("--detect-interval", type=int, default=1)
    ap.add_argument("--max-faces", type=int, default=0)
    ap.add_argument("--smoothing", type=float, default=0.5, help="EMA coefficient for outputs/boxes (weight of the current frame, 1 = none)")
    ap.add_argument("--weights", default=None, help="expression model weights (default py-feat v28; distilled student safetensors also OK)")
    ap.add_argument("--no-compile", action="store_true", help="do not use torch.compile (faster startup)")
    ap.add_argument("--no-gaze", action="store_true")
    ap.add_argument("--out", default=None, help="output path for the rendered video")
    ap.add_argument("--jsonl", default=None, help="save results as JSON, one line per frame")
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
        sys.exit(f"cannot open: {a.source}")

    print("[fujielab-fer] preparing models (torch.compile takes about a minute on first run)...", flush=True)
    sm = a.smoothing if a.smoothing < 1 else 0.0
    fer = FaceExpressionRecognizer(weights=a.weights, device=a.device, det_size=a.det_size, det_backend=a.det_backend,
                                   detect_interval=a.detect_interval, max_faces=a.max_faces, box_smoothing=sm,
                                   output_smoothing=sm, compile=not a.no_compile, with_gaze=not a.no_gaze)
    print(f"[fujielab-fer] ready (detector: {fer.detector.backend})", flush=True)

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
