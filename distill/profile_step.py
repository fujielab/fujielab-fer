"""Measure the breakdown of one training step (decode + augmentation, teacher, student forward/backward).

    CUDA_VISIBLE_DEVICES=1 python distill/profile_step.py --data ... --teacher ... --backbone ... --bs 128
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import Chips, augment, decode, load_index, load_teacher, losses, make_student, teacher_out, to_input


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--backbone", default="convnextv2_atto.fcmae_ft_in1k")
    ap.add_argument("--afg-channels", type=int, default=512)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    files, fid, off, ln, src, isval = load_index(Path(a.data))
    ds = Chips(files, fid, off, ln)
    rng = np.random.default_rng(0)
    teacher, tsd = load_teacher(a.teacher, dev)
    student = make_student({"backbone": a.backbone, "afg_channels": a.afg_channels}, tsd, dev, 0.05)
    opt = torch.optim.AdamW(student.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    tf, sf = (torch.compile(teacher), torch.compile(student)) if a.compile else (teacher, student)
    st = {"va": torch.ones(2, device=dev), "mesh": torch.ones(3, device=dev) * 0.1, "pose": torch.ones(6, device=dev),
          "bs": torch.ones(52, device=dev) * 0.1}
    T = {"read": [], "decode+aug": [], "teacher": [], "student f+b": []}
    for it in range(25):
        t0 = time.perf_counter()
        jp = [ds[i] for i in rng.choice(len(ds), a.bs)]
        t1 = time.perf_counter()
        x = to_input(augment(decode(jp, dev)))
        torch.cuda.synchronize(); t2 = time.perf_counter()
        t = teacher_out(tf, x)
        torch.cuda.synchronize(); t3 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            s = sf(x, gaze_logits=True)
        loss = sum(losses(s, t, st).values())
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize(); t4 = time.perf_counter()
        if it >= 5:
            for k, v in zip(T, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                T[k].append(v * 1000)
    tot = sum(np.median(v) for v in T.values())
    print(f"{a.backbone} afg{a.afg_channels} bs{a.bs} compile={a.compile}: "
          + ", ".join(f"{k} {np.median(v):.0f} ms" for k, v in T.items())
          + f" -> {a.bs / tot * 1000:.0f} img/s ({a.bs / (tot - np.median(T['read'])) * 1000:.0f} with reading in a separate "
          + "thread)"
          + f", peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
