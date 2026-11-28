"""Identity leakage: measure whether the speaker can be identified from a feature (in a different session).

    python facefeat/probe_identity.py --feats paraling_t,paraling_n,c5_t,gx_t,eye_t,c5_n

On MHHS (41 people, appearing in several human-human and human-system sessions), hold out one session per speaker
for evaluation and train a speaker classifier (logistic regression, standardization + PCA to 128 dims) on the rest.
The unit is the mean over a 2 s window (1 s hop). Higher accuracy means more identity leakage (chance = 1 / number
of speakers).

Feature names: ``paraling_{t,n}`` ((1), normalized), ``{c5,gx,eye}_{t,n}`` ((2), head inputs),
``enc:<name>`` ((3)(4) encoders registered in encoders.py).
"""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "facefeat"))
import data  # noqa: E402

WIN, HOP = 50, 25


def frame_feats(f, name: str):
    """npz -> (x [T, D], valid [T])."""
    if name.startswith("paraling_"):
        from fujielab_fer.features import Normalizer, RunningBaseline

        parts = name.split("_")                  # paraling_t or paraling_t_rb60
        m = parts[1]
        x, v = data.load_paraling(f, m)
        z = Normalizer.default(m)(x)
        z[~v] = 0
        if len(parts) > 2 and parts[2].startswith("rb"):
            z = RunningBaseline(z.shape[1], tau=float(parts[2][2:])).apply(z, v)
        return z, v
    if name.startswith("enc:"):
        import encoders

        return encoders.encode_file(name[4:], f)
    key, m = name.split("_")
    d = data.load_arrays(f, [f"{m}_{key}", "valid"])
    return d[f"{m}_{key}"].astype(np.float32), d["valid"]


def windows(x, v):
    out = []
    for s in range(0, len(x) - WIN + 1, HOP):
        vv = v[s:s + WIN]
        if vv.mean() >= 0.8:
            out.append(x[s:s + WIN][vv].mean(0))
    return np.array(out)


def session_of(meta) -> str:
    """Unit distinguishing separate recordings of the same person: session for MHHS, conversation for Seamless
    (I######## in the file name)."""
    import re

    if meta["corpus"] == "seamless":
        return re.search(r"_(I\d+)_", Path(meta["path"]).name).group(1)
    return Path(meta["path"]).parts[-3]


def probe(name: str, files) -> dict:
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    by_spk = collections.defaultdict(list)
    for f, meta in files:
        by_spk[meta["speaker"]].append((session_of(meta), f))
    Xtr, ytr, Xte, yte = [], [], [], []
    spks = [s for s, l in by_spk.items() if len({ss for ss, _ in l}) >= 2]
    for s in spks:
        sess = sorted({ss for ss, _ in by_spk[s]})
        test_sess = sess[-1]
        for ss, f in by_spk[s]:
            w = windows(*frame_feats(f, name))
            if len(w) == 0:
                continue
            (Xte if ss == test_sess else Xtr).append(w)
            (yte if ss == test_sess else ytr).append(np.full(len(w), spks.index(s)))
    Xtr, ytr, Xte, yte = map(np.concatenate, (Xtr, ytr, Xte, yte))
    steps = [StandardScaler()]
    if Xtr.shape[1] > 128:
        steps.append(PCA(128, random_state=0))
    clf = make_pipeline(*steps, LogisticRegression(max_iter=2000, C=1.0))
    clf.fit(Xtr, ytr)
    acc = float((clf.predict(Xte) == yte).mean())
    return {"feature": name, "dim": int(Xtr.shape[1]), "speakers": len(spks), "train_win": len(ytr),
            "test_win": len(yte), "acc": round(100 * acc, 1), "chance": round(100 / len(spks), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="paraling_t,paraling_n,c5_t,gx_t,eye_t,c5_n,gx_n,eye_n")
    ap.add_argument("--corpus", default="mhhs", choices=["mhhs", "seamless"])
    ap.add_argument("--splits", default="train,dev,test", help="e.g. only the test speakers (test) for seamless")
    ap.add_argument("--max-speakers", type=int, default=0)
    a = ap.parse_args()
    files = data.list_files(splits=tuple(a.splits.split(",")), corpora=(a.corpus,))
    if a.max_speakers:
        import collections as C

        sess = C.defaultdict(set)
        for _, m in files:
            sess[m["speaker"]].add(session_of(m))
        keep = sorted(s for s, ss in sess.items() if len(ss) >= 2)[: a.max_speakers]
        files = [(f, m) for f, m in files if m["speaker"] in keep]
    print(f"{a.corpus}: {len(files)} files", flush=True)
    for name in a.feats.split(","):
        r = probe(name, files)
        print(r, flush=True)


if __name__ == "__main__":
    main()
