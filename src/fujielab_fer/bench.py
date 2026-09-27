"""速度の計測: 検出・切り出し・表情のモデルの時間（中央値・p90）を、画像または動画のフレームで測る。

    uv run fujielab-fer-bench --source face.jpg            # 1 枚の画像を繰り返し
    uv run fujielab-fer-bench --source video.mp4 --detect-interval 3
    uv run fujielab-fer-bench                              # 画像なし: 表情のモデルだけ（1・2・4・8 顔）
"""

from __future__ import annotations

import argparse
import time

import numpy as np


def _stats(v):
    v = np.asarray(v)
    return f"{np.median(v):6.2f} ms（p90 {np.percentile(v, 90):6.2f}）"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=None)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--device", default=None)
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--det-backend", default="auto")
    ap.add_argument("--detect-interval", type=int, default=1)
    ap.add_argument("--weights", default=None, help="表情のモデルの重み（省略時は py-feat v28。蒸留した生徒の safetensors も可）")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-gaze", action="store_true")
    a = ap.parse_args(argv)

    import cv2
    import torch

    from .recognizer import FaceExpressionRecognizer

    t0 = time.time()
    fer = FaceExpressionRecognizer(weights=a.weights, device=a.device, det_size=a.det_size, det_backend=a.det_backend,
                                   detect_interval=a.detect_interval, compile=not a.no_compile,
                                   with_gaze=not a.no_gaze, with_blendshapes=not a.no_gaze)
    dev = fer.device
    name = torch.cuda.get_device_name(dev) if dev.startswith("cuda") else "cpu"
    print(f"device {name}、検出 {fer.detector.backend}（{a.det_size}）、compile {not a.no_compile}、"
          f"準備 {time.time() - t0:.0f} s")

    if a.source is None:
        for n in (1, 2, 4, 8):
            chips = np.random.randint(0, 255, (n, 256, 256, 3), np.uint8)
            for _ in range(10):
                fer.engine.run_packed(chips)
            ts = []
            for _ in range(a.n):
                s = time.perf_counter()
                fer.engine.run_packed(chips)
                ts.append((time.perf_counter() - s) * 1000)
            print(f"表情のモデル {n} 顔: {_stats(ts)} = {np.median(ts) / n:.2f} ms/顔")
        return

    img = cv2.imread(a.source)
    frames = None
    if img is None:
        cap = cv2.VideoCapture(a.source)
        frames = []
        while len(frames) < a.n:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
    rec = {"detect": [], "crop": [], "model": [], "total": []}
    nf = []
    for i in range(a.n + 10):
        fr = img if frames is None else frames[i % len(frames)]
        faces = fer(fr)
        if i >= 10:
            for k in rec:
                rec[k].append(fer.timings.get(k, 0.0))
            nf.append(len(faces))
    print(f"フレーム {fr.shape[1]}×{fr.shape[0]}、顔の数 平均 {np.mean(nf):.1f}")
    for k, v in rec.items():
        print(f"  {k:7s}: {_stats(v)}")
    print(f"  → {1000 / np.median(rec['total']):.0f} fps 相当")


if __name__ == "__main__":
    main()
