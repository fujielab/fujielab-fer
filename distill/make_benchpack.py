"""For distillation evaluation, pack face chips (same boxes as the benchmark) and ground truth of the fujielab-db
benchmark sets into a single file.

    # in the fujielab-db benchmark environment (uses ferbench and openpyxl)
    <fujielab-db>/benchmark/facial_expression/.venv/bin/python distill/make_benchpack.py --out benchpack.pkl

Contents per set: JPEG chips (256x256, py-feat crop), expression ground truth (index among 7 expressions, -1 if
none), VA, presence of 5 AUs (1, 2, 4, 6, 12) (intensity >= 2 for DISFA), and the benchmark's py-feat (pyfeat_v2)
predictions.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = Path("/autofs/diamond5/share/users/fujie/work/fujielab-db/benchmark/facial_expression")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BENCH))

CANON = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "angry"]   # py-feat's expression order
AUS5 = [1, 2, 4, 6, 12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpora", default="raf,affectnet,disfa,emotionet")
    a = ap.parse_args()
    from ferbench import datasets as D

    from fujielab_fer.crop import crop_chip

    pack = {}
    for corpus in a.corpora.split(","):
        df = D.load(corpus)
        bx = np.load(BENCH / f".cache/boxes/{corpus}.npz")
        pr = np.load(BENCH / f".cache/preds/{corpus}/pyfeat_v2.npz")
        k2b = dict(zip(bx["keys"], bx["box"]))
        k2p = {k: i for i, k in enumerate(pr["keys"])}
        df = df[df.key.isin(k2b) & df.key.isin(k2p)].reset_index(drop=True)
        jpgs = []
        for r in df.itertuples():
            chip, _ = crop_chip(D.load_image(r.src), k2b[r.key])
            jpgs.append(cv2.imencode(".jpg", chip, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        n = len(df)
        emo = np.full(n, -1, np.int64)
        if "label" in df:
            emo = np.array([CANON.index(x) if x in CANON else -1 for x in df.label], np.int64)
        va = df[["valence", "arousal"]].to_numpy(float) if "valence" in df else np.full((n, 2), np.nan)
        au = np.full((n, len(AUS5)), np.nan)
        for j, u in enumerate(AUS5):
            c = f"au_{u}"
            if c in df:
                v = df[c].to_numpy(float)
                au[:, j] = np.where(np.isnan(v), np.nan, (v >= 2).astype(float)) if corpus == "disfa" else v
        ri = np.array([k2p[k] for k in df.key])
        pack[corpus] = {"keys": df.key.to_numpy(), "jpg": jpgs, "emo": emo, "va": va, "au": au,
                        "subject": df["subject"].to_numpy() if "subject" in df else None,
                        "ref_emo": pr["probs"][ri], "ref_va": pr["va"][ri], "ref_au": pr["au"][ri]}
        print(f"{corpus}: {n} faces, JPEG {sum(map(len, jpgs)) / 1e6:.0f} MB", flush=True)
    with open(a.out, "wb") as f:
        pickle.dump({"aus5": AUS5, "emotions": CANON, "sets": pack}, f)


if __name__ == "__main__":
    main()
