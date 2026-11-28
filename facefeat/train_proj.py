"""(2) Learn a projection from the head-input vectors (c5, gX, eye) to an identity-removed embedding.

    python facefeat/train_proj.py --model t --out <runs>/proj_t

The head inputs (768 + 512 + 512 = 1792 dims for the teacher) contain the facial appearance as is, and identify the
speaker almost perfectly.
A per-frame MLP (-> 128 dims) is trained so that
- the normalized (1) vector (expression, VA, AU, blendshapes, head rotation, gaze) can be linearly reconstructed (L1)
- the speaker cannot be predicted from the mean/std over a 2 s window (gradient-reversal adversary)
Data: 2 s windows sampled at random from each file and kept in RAM.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "facefeat"))
sys.path.insert(0, str(ROOT / "src"))
import data  # noqa: E402

KEYS = ("c5", "gx", "eye")


class Projector(nn.Module):
    def __init__(self, in_dim, zdim=128, hidden=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, zdim))

    def forward(self, x):
        return self.net(x)


def proj_input(f, model, mean=None, std=None):
    d = data.load_arrays(f, [f"{model}_{k}" for k in KEYS] + ["valid"])
    x = np.concatenate([d[f"{model}_{k}"].astype(np.float32) for k in KEYS], -1)
    if mean is not None:
        x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return x, d["valid"]


def sample_windows(files, model, n_per_file, win, rng):
    from fujielab_fer.features import Normalizer

    norm = Normalizer.default(model)
    X, Y, S = [], [], []
    spk_index = {}
    for f, meta in files:
        x, v = proj_input(f, model)
        p, _ = data.load_paraling(f, model)
        y = norm(p)
        cand = [s for s in range(0, len(x) - win, win // 2) if v[s:s + win].all()]
        if not cand:
            continue
        for s in rng.choice(cand, min(n_per_file, len(cand)), replace=False):
            X.append(x[s:s + win].astype(np.float16))
            Y.append(y[s:s + win].astype(np.float16))
            S.append(spk_index.setdefault(meta["speaker"], len(spk_index)))
    return np.stack(X), np.stack(Y), np.array(S), spk_index


def main():
    from models import SpeakerAdversary

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="t")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-per-file", type=int, default=12)
    ap.add_argument("--win", type=int, default=50)
    ap.add_argument("--zdim", type=int, default=128)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--adv", type=float, default=1.0)
    ap.add_argument("--gpu", default="0")
    a = ap.parse_args()
    import os

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", a.gpu)
    dev = torch.device("cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({**vars(a), "arch": "proj"}, indent=1))
    rng = np.random.default_rng(0)
    t0 = time.time()
    X, Y, S, spk = sample_windows(data.list_files(splits=("train",)), a.model, a.n_per_file, a.win, rng)
    Xd, Yd, _, _ = sample_windows(data.list_files(splits=("dev",)), a.model, 4, a.win, rng)
    mean = X.reshape(-1, X.shape[-1]).astype(np.float32).mean(0)
    std = X.reshape(-1, X.shape[-1]).astype(np.float32).std(0) + 1e-3
    print(f"windows: train {len(X)} (speakers {len(spk)}), val {len(Xd)}; input {X.shape[-1]} dims; "
          f"loading {time.time() - t0:.0f} s",
          flush=True)
    mean_t, std_t = torch.tensor(mean, device=dev), torch.tensor(std, device=dev)
    Xg, Yg, Sg = torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev), torch.from_numpy(S).to(dev)
    net = Projector(X.shape[-1], a.zdim).to(dev)
    dec = nn.Linear(a.zdim, Y.shape[-1]).to(dev)                 # linearly reconstructable (= information is plainly encoded)
    adv = SpeakerAdversary(a.zdim, len(spk)).to(dev)
    opt = torch.optim.AdamW(list(net.parameters()) + list(dec.parameters()) + list(adv.parameters()), lr=a.lr,
                            weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    valid_all = torch.ones(a.bs, a.win, dtype=torch.bool, device=dev)
    log = open(out / "log.jsonl", "a")
    run = {}
    for step in range(1, a.steps + 1):
        i = torch.randint(0, len(Xg), (a.bs,), device=dev)
        x = (Xg[i].float() - mean_t) / std_t
        z = net(x)
        rec = F.l1_loss(dec(z), Yg[i].float())
        lam = a.adv * min(1.0, step / (0.2 * a.steps))
        logits = adv(z, valid_all, lam)
        ce = F.cross_entropy(logits, Sg[i])
        opt.zero_grad(set_to_none=True)
        (rec + ce).backward()
        opt.step()
        sched.step()
        for k, v in {"rec": float(rec), "adv_ce": float(ce), "adv_acc": float((logits.argmax(-1) == Sg[i]).float().mean())}.items():
            run[k] = run.get(k, 0) + v
        if step % 500 == 0:
            net.eval()
            with torch.no_grad():
                xd = (torch.from_numpy(Xd).to(dev).float() - mean_t) / std_t
                rd = float(F.l1_loss(dec(net(xd)), torch.from_numpy(Yd).to(dev).float()))
            net.train()
            rec_ = {"step": step, **{k: round(v / 500, 4) for k, v in run.items()}, "dev_rec": round(rd, 4), "lam": lam}
            print(json.dumps(rec_), flush=True)
            log.write(json.dumps(rec_) + "\n")
            run = {}
    torch.save({"net": net.state_dict(), "dec": dec.state_dict(), "args": {**vars(a), "arch": "proj"},
                "in_dim": X.shape[-1], "zdim": a.zdim, "feat_mean": mean.tolist(), "feat_std": std.tolist(),
                "names": None}, out / "last.pt")


if __name__ == "__main__":
    main()
