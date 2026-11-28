"""Measure the inference speed of candidate distillation students (different backbones) before training their weights
(speed does not depend on the weights).

    uv run python tools/speed_students.py --device cuda          # GPU (CUDA Graph, with and without compile)
    uv run python tools/speed_students.py --device cpu --threads 4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fujielab_fer._pyfeat_v2 import MultitaskV28
from fujielab_fer.engine import MultitaskEngine

BACKBONES = {"tiny (teacher)": "convnextv2_tiny.fcmae_ft_in22k_in1k", "nano": "convnextv2_nano.fcmae_ft_in22k_in1k",
             "pico": "convnextv2_pico.fcmae_ft_in1k", "femto": "convnextv2_femto.fcmae_ft_in1k",
             "atto": "convnextv2_atto.fcmae_ft_in1k"}


def wall(fn, n):
    for _ in range(max(3, n // 10)):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return np.median(ts) * 1000


def kernel_ms(fn, n=20):
    import torch.profiler as P

    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    with P.profile(activities=[P.ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    return sum(e.self_device_time_total for e in prof.key_averages()) / n / 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    if a.device == "cpu":
        torch.set_num_threads(a.threads)
    print(torch.cuda.get_device_name() if a.device == "cuda" else f"CPU {a.threads} threads", flush=True)
    chips1 = np.random.randint(0, 255, (1, 256, 256, 3), np.uint8)
    chips8 = np.random.randint(0, 255, (8, 256, 256, 3), np.uint8)
    for name, bb in BACKBONES.items():
        if a.only and name.split(" (")[0] not in a.only.split(","):
            continue
        m = MultitaskV28({"backbone": bb})
        m.afg.fuse()
        nparam = sum(p.numel() for p in m.parameters()) / 1e6
        if a.device == "cpu":
            eng = MultitaskEngine(model=m, device="cpu")
            print(f"{name:10s} {nparam:5.1f}M  CPU B=1 {wall(lambda: eng.run_packed(chips1), 30):7.1f} ms", flush=True)
            continue
        row = f"{name:10s} {nparam:5.1f}M"
        for comp in (False, True):
            eng = MultitaskEngine(model=m, device="cuda", compile=comp, max_batch=8)
            eng.warmup([1, 8])
            w1, k1 = wall(lambda: eng.run_packed(chips1), 200), kernel_ms(lambda: eng.run_packed(chips1))
            w8 = wall(lambda: eng.run_packed(chips8), 100)
            row += f" | {'compile' if comp else 'graph  '} B=1 {w1:5.2f} ms (GPU {k1:4.2f}) B=8 {w8 / 8:5.2f} ms/face"
            del eng
            torch.cuda.empty_cache()
        print(row, flush=True)


if __name__ == "__main__":
    main()
