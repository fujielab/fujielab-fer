"""For each engine setting, measure speed (wall clock and total GPU kernel time) and deviation from py-feat's fp32
outputs.

    uv run python tools/tune_engine.py [--variants graph,cl,compile,...]

GPU kernel time is the sum of kernels from torch.profiler, a measure less affected by GPU contention with other
processes. Deviation is the mean/max |diff| against py-feat MultitaskModel (fp32) on 64 RAF-DB faces from the
fujielab-db benchmark.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fujielab_fer.crop import crop_chips
from fujielab_fer.engine import MultitaskEngine, resolve_weights

BENCH = Path("/autofs/diamond5/share/users/fujie/work/fujielab-db/benchmark/facial_expression")
RAF_IMG = Path("/autofs/diamond2/share/corpus/RAF/extracted/basic/Image/original")

VARIANTS = {
    "eager": dict(cuda_graph=False, channels_last=False),
    "graph": dict(channels_last=False),
    "graph+cl": dict(),
    "graph+cl-gaze-bs": dict(with_gaze=False, with_blendshapes=False),
    "compile": dict(compile=True),
    "compile-maxat": dict(compile="max-autotune"),
    "fp16": dict(amp_dtype="fp16"),
}


def kernel_ms(fn, n=20):
    import torch.profiler as P

    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    with P.profile(activities=[P.ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    tot = sum(e.self_device_time_total for e in prof.key_averages())
    return tot / n / 1000


def wall_ms(fn, n=100):
    for _ in range(10):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return np.median(ts) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()
    dev = "cuda"
    w = resolve_weights()
    print(torch.cuda.get_device_name(), torch.__version__)

    bx = np.load(BENCH / ".cache/boxes/raf.npz")
    idx = np.linspace(0, len(bx["keys"]) - 1, a.n).astype(int)
    chips = np.concatenate([crop_chips(cv2.imread(str(RAF_IMG / f"{bx['keys'][i]}.jpg")), [bx["box"][i]])[0]
                            for i in idx])

    ref = MultitaskEngine(w, device=dev, amp=False, cuda_graph=False, channels_last=False).run(chips)
    keys = ["au", "emotion", "va", "gaze", "mesh"]
    print(f"{'variant':18s}{'wall B=1':>10s}{'kern B=1':>10s}{'wall B8/face':>12s}{'kern B8/face':>12s}  "
          + "  ".join(f"{k:>13s}" for k in keys) + "   argmax")
    for v in a.variants.split(","):
        kw = dict(VARIANTS[v])
        t0 = time.time()
        eng = MultitaskEngine(w, device=dev, max_batch=8, **kw)
        eng.warmup([1, 8])
        prep = time.time() - t0
        out = eng.run(chips)
        c1, c8 = chips[:1], chips[:8]
        w1, k1 = wall_ms(lambda: eng.run_packed(c1)), kernel_ms(lambda: eng.run_packed(c1))
        w8, k8 = wall_ms(lambda: eng.run_packed(c8), 50), kernel_ms(lambda: eng.run_packed(c8))
        diffs = []
        for k in keys:
            d = np.abs(getattr(out, k).astype(float) - getattr(ref, k))
            diffs.append(f"{np.nanmean(d):.4f}/{np.nanmax(d):.3f}")
        agree = (out.emotion.argmax(1) == ref.emotion.argmax(1)).mean()
        print(f"{v:18s}{w1:10.2f}{k1:10.2f}{w8 / 8:12.2f}{k8 / 8:12.2f}  " + "  ".join(f"{s:>13s}" for s in diffs)
              + f"   {agree:.3f}   (setup {prep:.0f} s)", flush=True)
        del eng
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
