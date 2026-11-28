"""Lists of videos used as training data for the face time-series features (labels are not used).

One item = one video showing one person's face (or a rectangle of it). ``speaker`` is the speaker (used for the
identity-leakage evaluation and the speaker-level split); ``group`` is the unit of the train/val split (so that the
same person or session does not appear in both).

Not used (policy of 2026-10-06):
- Tabidachi, CEJC (used for evaluation in the turn-taking benchmark)
- evaluation sets of the face benchmarks (DISFA, AIST, CK+, AMI, etc.)
- the Zoom versions of Hazumi (2010, 2012, 2105; the person appears side by side with the agent, and which one is
  the human cannot be decided without looking at the images)
"""

from __future__ import annotations

import csv
import glob
import os
import re
from pathlib import Path

D2 = Path("/autofs/diamond2/share/corpus")
D5 = Path("/autofs/diamond5/share/corpus")
MHHS = D5 / "MHHS"
# verdict values in MHHS/sessions.tsv ("accepted", "conditionally accepted"); kept in Japanese to match the file
OK_VERDICT = ("採用", "条件付き採用")


def _item(corpus, path, speaker, group, crop=None, lang=None):
    return {"corpus": corpus, "path": str(path), "speaker": speaker, "group": group, "crop": crop, "lang": lang,
            "key": f"{corpus}/" + re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.relpath(path, "/autofs"))}


def mhhs() -> list[dict]:
    """MHHS: human-human uses the tracked and corrected face videos (one per person); human-system crops the right side
    of the screen (the human's camera)."""
    import yaml

    items = []
    for row in csv.DictReader(open(MHHS / "sessions.tsv"), delimiter="\t"):
        if row["verdict"] not in OK_VERDICT:
            continue
        d = MHHS / row["name"]
        meta = yaml.safe_load(open(d / "meta.yaml"))
        sides = meta.get("sides", {})
        if row["type"] == "human-human":
            for side in ("L", "R"):
                f = d / "interim" / f"{side}v_face.mp4"
                if f.exists():
                    items.append(_item("mhhs_hh", f, f"mhhs:{sides[side]}", f"mhhs:{sides[side]}", lang="ja"))
        else:
            lay = meta.get("processing", {}).get("hs", {}).get("layout", {})
            f = d / "final" / f"{row['name']}.mp4"
            if f.exists() and "user" in lay:
                items.append(_item("mhhs_hs", f, f"mhhs:{sides['R']}", f"mhhs:{sides['R']}", crop=lay["user"],
                                   lang="ja"))
    return items


def noxi() -> list[dict]:
    """NoXi, NoXi-J: one-on-one expert/novice. Speaker = session and role (an expert may appear in several sessions,
    but we split by session without using the mapping table)."""
    items = []
    for f in sorted(glob.glob(str(D5 / "Noxi" / "Noxi*" / "*" / "*" / "*.video.mp4"))):
        sess = Path(f).parent.name
        role = Path(f).name.split(".")[0]
        items.append(_item("noxi", f, f"noxi:{sess}:{role}", f"noxi:{sess}"))
    return items


def hazumi() -> list[dict]:
    """The face-to-face versions of Hazumi (1712, 1902, 1911). The file name (e.g. 1911F2001) is the participant."""
    items = []
    for d in ("Hazumi1712_video", "Hazumi1902_video", "Hazumi1911_video"):
        for f in sorted(glob.glob(str(D2 / "Hazumi" / "extracted" / d / "**" / "*.mp4"), recursive=True)):
            pid = Path(f).stem
            items.append(_item("hazumi", f, f"hazumi:{pid}", f"hazumi:{pid}", lang="ja"))
    return items


def seamless(max_sec_per_speaker: float | None = None, splits=("train", "dev", "test")) -> list[dict]:
    """Seamless Interaction (naturalistic): frontal close-up of one person. P#### in the file name is the speaker.
    With ``max_sec_per_speaker``, take only up to that many seconds from the start per speaker (limit volume in
    favor of speaker diversity)."""
    items = []
    root = D5 / "seamless_interaction" / "raw" / "naturalistic"
    for split in splits:
        for f in sorted(glob.glob(str(root / split / "*" / "*" / "*.mp4"))):
            m = re.search(r"_(P\d+)\.mp4$", f)
            spk = f"seamless:{m.group(1)}" if m else f"seamless:{Path(f).stem}"
            items.append(_item("seamless", f, spk, spk, lang="en"))
    if max_sec_per_speaker:
        # limit by file count without checking durations (about 3 min per file on average)
        per = max(1, int(round(max_sec_per_speaker / 180)))
        seen: dict = {}
        out = []
        for it in items:
            if seen.get(it["speaker"], 0) < per:
                seen[it["speaker"]] = seen.get(it["speaker"], 0) + 1
                out.append(it)
        items = out
    return items


def mosei() -> list[dict]:
    """CMU-MOSEI (YouTube monologues). There are no speaker IDs, so each video is treated as a speaker (not used for the
    speaker evaluation)."""
    return [_item("mosei", f, f"mosei:{Path(f).stem}", f"mosei:{Path(f).stem}", lang="en")
            for f in sorted(glob.glob(str(D2 / "CMU-MOSEI" / "Raw" / "Videos" / "Full" / "Combined" / "*.mp4")))]


SOURCES = {"mhhs": mhhs, "noxi": noxi, "hazumi": hazumi, "seamless": seamless, "mosei": mosei}


def build(names: list[str], seamless_max_sec: float | None = None) -> list[dict]:
    items = []
    for n in names:
        items += seamless(seamless_max_sec) if n == "seamless" else SOURCES[n]()
    return items


if __name__ == "__main__":
    import collections
    import sys

    its = build(sys.argv[1].split(",") if len(sys.argv) > 1 else list(SOURCES), seamless_max_sec=360)
    c = collections.Counter(i["corpus"] for i in its)
    s = collections.Counter(i["corpus"] for i in {i["speaker"]: i for i in its}.values())
    print({k: (c[k], s[k]) for k in c}, "(files, speakers)")
