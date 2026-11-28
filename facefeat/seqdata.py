"""Training data for the sequence models ((3) temporal encoder, (4) tokenizer): 25 Hz sequences of the normalized (1)
vectors.

    python facefeat/seqdata.py build --model t      # -> <cache>/paraling_t_{train,dev,test}.npz

All files of a split are concatenated into one (x [N,86] float16, valid [N], file boundaries, speaker ids, corpus ids).
During training, windows of ``win`` frames (default 250 = 10 s) are drawn from places where at least half of the
frames have a face.
Frames without a face get x = 0 (the mean of the normalized values), and valid is passed as one extra input dimension
(the loss uses valid frames only).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "facefeat"))
import data  # noqa: E402

CACHE = Path("/autofs/diamond5/share/users/fujie/work/fujielab-fer-data/seqcache")


def build(model: str, split: str, stats_model: str | None = None, baseline: float = 0.0) -> Path:
    """``baseline`` > 0: build a version with causal baseline subtraction (time constant in seconds,
    features.RunningBaseline) applied per file."""
    from fujielab_fer.features import Normalizer, RunningBaseline

    norm = Normalizer.default(stats_model or model)
    files = data.list_files(splits=(split,))
    xs, vs, starts, spk, corp, keys = [], [], [0], [], [], []
    for f, meta in files:
        x, v = data.load_paraling(f, model)
        z = norm(x)
        z[~v] = 0.0
        if baseline:
            z = RunningBaseline(z.shape[1], tau=baseline).apply(z, v)
            z[~v] = 0.0
        xs.append(z.astype(np.float16))
        vs.append(v)
        starts.append(starts[-1] + len(z))
        spk.append(meta["speaker"])
        corp.append(meta["corpus"])
        keys.append(str(f))
    CACHE.mkdir(parents=True, exist_ok=True)
    tag = f"paraling_{model}" + (f"_rb{baseline:g}" if baseline else "")
    p = CACHE / f"{tag}_{split}.npz"
    np.savez(p, x=np.concatenate(xs), valid=np.concatenate(vs), starts=np.array(starts, np.int64),
             speaker=np.array(spk), corpus=np.array(corp), files=np.array(keys), names=np.array(norm.names))
    print(f"{p}: {len(files)} files, {starts[-1]} frames ({starts[-1] / 25 / 3600:.1f} h)", flush=True)
    return p


class SeqSet:
    """Cache -> window sampler. ``speaker_index`` maps speakers to consecutive ids (training-split speakers only; others
    get -1)."""

    def __init__(self, path, win: int = 250, min_valid: float = 0.5, speaker_index: dict | None = None):
        d = np.load(path)
        self.x, self.valid, self.starts = d["x"], d["valid"], d["starts"]
        self.speaker, self.corpus, self.names = d["speaker"], d["corpus"], list(d["names"])
        self.win = win
        if speaker_index is None:
            speaker_index = {s: i for i, s in enumerate(sorted(set(self.speaker.tolist())))}
        self.speaker_index = speaker_index
        # Window candidates: starts (in 1 s steps) of windows within a file that have a face in at least half the frames
        cand, fid = [], []
        cv = np.concatenate([[0], np.cumsum(self.valid)])
        for i in range(len(self.starts) - 1):
            s, e = self.starts[i], self.starts[i + 1]
            for t in range(s, e - win + 1, 25):
                if (cv[t + win] - cv[t]) >= min_valid * win:
                    cand.append(t)
                    fid.append(i)
        self.cand, self.fid = np.array(cand, np.int64), np.array(fid, np.int64)
        self.spk_id = np.array([speaker_index.get(s, -1) for s in self.speaker], np.int64)

    def __len__(self):
        return len(self.cand)

    def batch(self, idx, rng=None, jitter: bool = True):
        """Array of candidate indices -> (x [B,win,D] float32, valid [B,win], speaker [B]). ``jitter`` shifts the
        start by +/-12 frames."""
        t0 = self.cand[idx].copy()
        if jitter and rng is not None:
            lo = self.starts[self.fid[idx]]
            hi = self.starts[self.fid[idx] + 1] - self.win
            t0 = np.clip(t0 + rng.integers(-12, 13, len(idx)), lo, hi)
        ii = t0[:, None] + np.arange(self.win)[None]
        return self.x[ii].astype(np.float32), self.valid[ii], self.spk_id[self.fid[idx]]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--model", default="t")
    b.add_argument("--splits", default="train,dev,test")
    b.add_argument("--baseline", type=float, default=0.0,
                   help="time constant of causal baseline subtraction (s, 0 = none)")
    a = ap.parse_args()
    for s in a.splits.split(","):
        build(a.model, s, baseline=a.baseline)


if __name__ == "__main__":
    main()
