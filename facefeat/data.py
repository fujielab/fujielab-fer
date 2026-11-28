"""Loading of the extracted face-feature time series (extract.py's npz) and the speaker-level train/val/test split.

Split (so that no person appears in both training and evaluation):
- Seamless, NoXi: the official splits (train / dev(val) / test)
- MHHS: of the 41 people, 8 test and 4 val people fixed by md5 order (both their human-human and human-system
  sessions go to the same side)
- Hazumi, MOSEI: 10% each for val and test by md5 of the participant (video)
"""

from __future__ import annotations

import glob
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

SEQ = Path("/autofs/diamond5/share/users/fujie/work/fujielab-fer-data/seqfeat")
MHHS_TEST_N, MHHS_DEV_N = 8, 4


def _h(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


@lru_cache(maxsize=1)
def _mhhs_split() -> dict:
    import csv

    spk = set()
    for row in csv.DictReader(open("/autofs/diamond5/share/corpus/MHHS/sessions.tsv"), delimiter="\t"):
        for k in ("L", "R"):
            if row[k].startswith("T"):
                spk.add(row[k])
    order = sorted(spk, key=lambda s: _h("mhhs:" + s))
    out = {s: "test" for s in order[:MHHS_TEST_N]}
    out.update({s: "dev" for s in order[MHHS_TEST_N:MHHS_TEST_N + MHHS_DEV_N]})
    return out


def split_of(meta: dict) -> str:
    c, p = meta["corpus"], meta["path"]
    if c == "seamless":
        for s in ("train", "dev", "test"):
            if f"/naturalistic/{s}/" in p:
                return s
    if c == "noxi":
        return "train" if "/train/" in p else ("dev" if "/val/" in p else "test")
    if c.startswith("mhhs"):
        return _mhhs_split().get(meta["speaker"].split(":")[1], "train")
    r = _h(meta["group"]) % 10
    return "test" if r == 0 else ("dev" if r == 1 else "train")


def list_files(root: Path = SEQ, splits=("train",), corpora=None) -> list[tuple[Path, dict]]:
    """[(npz path, meta)] (loading meta is cheap: only the npz's meta is opened)."""
    out = []
    for f in sorted(glob.glob(str(root / "*" / "*.npz"))):
        if f.endswith(".tmp.npz"):
            continue
        if corpora and Path(f).parent.name not in corpora and not any(Path(f).parent.name.startswith(c) for c in corpora):
            continue
        with np.load(f) as d:
            meta = json.loads(str(d["meta"]))
        if split_of(meta) in splits:
            out.append((Path(f), meta))
    return out


def load_paraling(f, model: str = "t", groups=None) -> tuple[np.ndarray, np.ndarray]:
    """npz -> (x [T, D] the (1) vector before normalization, valid [T])."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from fujielab_fer.features import DEFAULT_GROUPS, paraling_raw

    with np.load(f) as d:
        x = paraling_raw(d[f"{model}_au"], d[f"{model}_emo"], d[f"{model}_va"], d[f"{model}_pose"], d[f"{model}_gaze"],
                         d[f"{model}_bs"], groups or DEFAULT_GROUPS)
        return x, d["valid"].copy()


def load_arrays(f, keys: list[str]) -> dict:
    with np.load(f) as d:
        return {k: d[k] for k in keys}
