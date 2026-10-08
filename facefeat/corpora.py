"""顔の時系列の特徴の学習データにする動画の一覧（ラベルは使わない）。

1 項目 = 1 人の顔が映る 1 本の動画（またはその一部の矩形）。``speaker`` は話者（個人性の漏れの評価・話者単位の分割に使う）、
``group`` は学習・検証の分割の単位（同じ人・同じセッションが学習と検証にまたがらないように）。

使わないもの（2026-10-06 の方針）:
- Tabidachi・CEJC（ターンテイキングのベンチマークの評価に使っている）
- 顔のベンチマークの評価の集合（DISFA・AIST・CK+・AMI など）
- Hazumi の Zoom 版（2010・2012・2105。エージェントと並ぶ画面で、どちらが人か画像を見ずには決められない）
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
OK_VERDICT = ("採用", "条件付き採用")


def _item(corpus, path, speaker, group, crop=None, lang=None):
    return {"corpus": corpus, "path": str(path), "speaker": speaker, "group": group, "crop": crop, "lang": lang,
            "key": f"{corpus}/" + re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.relpath(path, "/autofs"))}


def mhhs() -> list[dict]:
    """MHHS: 人同士は追跡・補正済みの顔の動画（1 人 1 本）、人とシステムは画面の右（人のカメラ）を切り出す。"""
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
    """NoXi・NoXi-J: 専門家と初心者の 1 対 1。話者はセッションと役割（専門家は複数のセッションに出ることがあるが、
    対応表は使わずセッション単位で分割する）。"""
    items = []
    for f in sorted(glob.glob(str(D5 / "Noxi" / "Noxi*" / "*" / "*" / "*.video.mp4"))):
        sess = Path(f).parent.name
        role = Path(f).name.split(".")[0]
        items.append(_item("noxi", f, f"noxi:{sess}:{role}", f"noxi:{sess}"))
    return items


def hazumi() -> list[dict]:
    """Hazumi の対面の版（1712・1902・1911）。ファイル名（例 1911F2001）が参加者。"""
    items = []
    for d in ("Hazumi1712_video", "Hazumi1902_video", "Hazumi1911_video"):
        for f in sorted(glob.glob(str(D2 / "Hazumi" / "extracted" / d / "**" / "*.mp4"), recursive=True)):
            pid = Path(f).stem
            items.append(_item("hazumi", f, f"hazumi:{pid}", f"hazumi:{pid}", lang="ja"))
    return items


def seamless(max_sec_per_speaker: float | None = None, splits=("train", "dev", "test")) -> list[dict]:
    """Seamless Interaction（naturalistic）: 1 人の正面のアップ。ファイル名の P#### が話者。
    ``max_sec_per_speaker`` を与えると、話者ごとに先頭からその秒数まで（話者の多様さを優先して量を抑える）。"""
    items = []
    root = D5 / "seamless_interaction" / "raw" / "naturalistic"
    for split in splits:
        for f in sorted(glob.glob(str(root / split / "*" / "*" / "*.mp4"))):
            m = re.search(r"_(P\d+)\.mp4$", f)
            spk = f"seamless:{m.group(1)}" if m else f"seamless:{Path(f).stem}"
            items.append(_item("seamless", f, spk, spk, lang="en"))
    if max_sec_per_speaker:
        # 長さは見ずに本数で抑える（1 本 平均 約 3 分）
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
    """CMU-MOSEI（YouTube の独白）。話者の ID は無いので動画を話者とみなす（話者の評価には使わない）。"""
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
    print({k: (c[k], s[k]) for k in c}, "（本数、話者）")
