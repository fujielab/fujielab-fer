"""Compare the engine's speed with py-feat itself (called the same way as in the benchmark).

    uv run python tools/speed_engine.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fujielab_fer.crop import crop_chips
from fujielab_fer.engine import MultitaskEngine, resolve_weights


def bench(fn, n=100, warm=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    ts = np.array(ts) * 1000
    return np.median(ts), np.percentile(ts, 90)


def main():
    dev = "cuda"
    w = resolve_weights()
    print(torch.cuda.get_device_name(), torch.__version__)
    frame = np.random.randint(0, 255, (720, 1280, 3), np.uint8)
    box = np.array([[500., 200., 700., 450.]])

    from feat.multitask.inference import MultitaskModel
    from feat.utils.image_operations import extract_face_square_pad_torch

    ref = MultitaskModel(device=dev, weights_path=w)

    def pyfeat_1face():
        fr = torch.from_numpy(np.ascontiguousarray(frame[:, :, ::-1])).permute(2, 0, 1)[None].to(dev).float() / 255
        c, _ = extract_face_square_pad_torch(fr, torch.tensor(box, device=dev, dtype=torch.float32), face_size=256,
                                             expand_bbox=1.2, frame_idx=torch.zeros(1, dtype=torch.long, device=dev))
        return ref(c)

    m, p90 = bench(pyfeat_1face)
    print(f"{'py-feat (as in bench: 720p to GPU + crop + infer)':52s} B=1: {m:6.2f} ms (p90 {p90:6.2f})")

    rows = [("engine eager", dict(cuda_graph=False)),
            ("engine CUDA Graph", dict()),
            ("engine CUDA Graph, no gaze/blendshapes", dict(with_gaze=False, with_blendshapes=False)),
            ("engine CUDA Graph, channels_last", dict(channels_last=True))]
    for name, kw in rows:
        eng = MultitaskEngine(w, device=dev, max_batch=16, **kw)
        for B in (1, 4, 16):
            boxes = np.repeat(box, B, 0)

            def f():
                chips, _ = crop_chips(frame, boxes)
                return eng.run_packed(chips)

            m, p90 = bench(f, n=60 if B > 1 else 100)
            print(f"{name:52s} B={B:2d}: {m:6.2f} ms (p90 {p90:6.2f}) = {m / B:5.2f} ms/face")
        del eng
        torch.cuda.empty_cache()

    t = bench(lambda: crop_chips(frame, box), n=200)[0]
    print(f"cv2 crop, 1 face: {t:.3f} ms")


if __name__ == "__main__":
    main()
