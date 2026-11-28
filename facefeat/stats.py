"""Compute the normalization coefficients (mean, std) of (1) from the face-feature time series of the training split.

    python facefeat/stats.py                 # -> src/fujielab_fer/assets/paraling_stats_{t,n}.json

- Collect frames with a face from the training split (data.split_of), every 5th frame (0.2 s)
- Equalize the weight of each corpus (so the mean is not pulled toward Seamless, which dominates by volume)
- Compute for all groups (including the optional ``pos``); select them at use time with
  ``Normalizer.default(groups=...)``
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "facefeat"))
import data  # noqa: E402
from fujielab_fer.features import GROUPS, Normalizer, feature_names  # noqa: E402

ALL = tuple(GROUPS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "src" / "fujielab_fer" / "assets"))
    a = ap.parse_args()
    files = data.list_files(splits=("train",))
    print(f"training split: {len(files)} files", flush=True)
    for model in ("t", "n"):
        xs, corpus = [], []
        for f, meta in files:
            x, v = data.load_paraling(f, model, ALL)
            x = x[v][:: a.stride]
            xs.append(x)
            corpus += [meta["corpus"].split("_")[0]] * len(x)       # merge mhhs_hh and mhhs_hs into mhhs
        x = np.concatenate(xs)
        corpus = np.array(corpus)
        cnt = collections.Counter(corpus.tolist())
        w = np.array([1.0 / cnt[c] for c in corpus])
        st = Normalizer.fit(x, feature_names(ALL), w, model=model, frames=dict(cnt), stride=a.stride,
                            created=time.strftime("%Y-%m-%d"),
                            note="mean/std with equal weight per corpus (training split, frames with a face)")
        p = Path(a.out) / f"paraling_stats_{model}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(st, ensure_ascii=False, indent=1))
        print(f"{p}: {len(x)} frames {dict(cnt)}", flush=True)


if __name__ == "__main__":
    main()
