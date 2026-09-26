"""自前の SCRFD と insightface の SCRFD（ベンチマークの共通の枠）が同じ枠を返すか・速さを確かめる。

    uv run python tools/check_detector.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: F401  （onnxruntime より先に torch の CUDA のライブラリを読む）

from fujielab_fer.detector import SCRFD

RAF_IMG = Path("/autofs/diamond2/share/corpus/RAF/extracted/basic/Image/original")
BENCH = Path("/autofs/diamond5/share/users/fujie/work/fujielab-db/benchmark/facial_expression")


def main():
    det = SCRFD(device="cuda")
    print("providers:", det.providers)
    bx = np.load(BENCH / ".cache/boxes/raf.npz")
    idx = np.linspace(0, len(bx["keys"]) - 1, 100).astype(int)
    errs = []
    for i in idx:
        img = cv2.imread(str(RAF_IMG / f"{bx['keys'][i]}.jpg"))
        h, w = img.shape[:2]
        # ベンチマークと同じく、長辺 1000 未満の画像は周りを 50% 灰色で埋めてから検出
        pad = int(0.5 * max(h, w)) if max(h, w) < 1000 else 0
        big = np.full((h + 2 * pad, w + 2 * pad, 3), 127, np.uint8)
        big[pad:pad + h, pad:pad + w] = img
        boxes, scores, _ = det.detect(big)
        if len(boxes) == 0:
            errs.append(np.inf)
            continue
        boxes = boxes - pad
        d = np.abs(boxes - bx["box"][i]).max(1).min()
        errs.append(d)
    errs = np.array(errs)
    print(f"ベンチマークの枠との差（画素、最も近い検出）: median {np.median(errs):.3f}, max {errs.max():.3f}")

    frame = cv2.resize(cv2.imread(str(RAF_IMG / f"{bx['keys'][0]}.jpg")), (1280, 720))
    for S in (640, 480, 320):
        d = SCRFD(device="cuda", det_size=S)
        for _ in range(10):
            d.detect(frame)
        ts = []
        for _ in range(100):
            t = time.perf_counter()
            d.detect(frame)
            ts.append(time.perf_counter() - t)
        print(f"det_size={S}: {np.median(ts) * 1000:.2f} ms（p90 {np.percentile(ts, 90) * 1000:.2f}）")


if __name__ == "__main__":
    main()
