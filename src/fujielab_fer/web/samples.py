"""Video input for the web demo: dialogue videos picked from the lab's corpora, converted to a browser-playable form.

- MHHS human-human: ``final/<name>_face.mp4`` (the two faces side by side, with audio)
- MHHS human-system: ``final/<name>.mp4`` (agent on the left, human on the right)
- Tabidachi: ``processed/mp4/<id>.mp4`` (Zoom screen; one each from adult, elderly and child speakers)
- Seamless (evaluation split): the two participants of the same conversation (same S and I) side by side (top 55% if
  the video is portrait, since it shows the whole body), with the audio mixed

Conversion: ``duration`` seconds starting at ``start`` seconds, to H.264 (8 bit, yuv420p), height 720, AAC (Seamless is
10 bit, which browsers cannot play; this also avoids sending large videos). The result is ``cache_dir/<id>.mp4`` (never
rebuilt). Conversion runs in background threads and reports a state (ready, preparing, error). On machines that cannot
see the shared storage holding the corpora, the list is empty.

The Japanese strings below are display data for the UI's Japanese mode (``corpus_ja`` / ``title``) and a value of the
corpus metadata (``ACCEPTED``); English counterparts are sent as ``corpus_en`` / ``title_en``.
"""

from __future__ import annotations

import csv
import glob
import os
import re
import subprocess
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MHHS = Path("/autofs/diamond5/share/corpus/MHHS")
TABIDACHI = Path("/autofs/diamond3/share/corpus/Tabidachi")
SEAMLESS = Path("/autofs/diamond5/share/corpus/seamless_interaction/raw/naturalistic")
# Corpus display names (Japanese for the UI's Japanese mode, English otherwise)
CORPUS_JA = {"mhhs_hh": "MHHS 人同士", "mhhs_hs": "MHHS 人とシステム", "tabidachi": "Tabidachi", "seamless": "Seamless"}
CORPUS_EN = {"mhhs_hh": "MHHS human-human", "mhhs_hs": "MHHS human-system", "tabidachi": "Tabidachi",
             "seamless": "Seamless"}
ACCEPTED = "採用"    # value of the ``verdict`` column of MHHS ``sessions.tsv`` for usable sessions


def discover(n_per: int = 3) -> list[dict]:
    """``n_per`` videos per corpus (deterministic). {"id", "corpus", "title" (ja), "title_en", "inputs": [paths]}."""
    out: list[dict] = []
    try:
        out += _mhhs(n_per)
    except OSError:
        pass
    try:
        out += _tabidachi(n_per)
    except OSError:
        pass
    try:
        out += _seamless(n_per)
    except OSError:
        pass
    return out


def _mhhs(n_per):
    with open(MHHS / "sessions.tsv", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh, delimiter="\t") if r["verdict"] == ACCEPTED]
    out = []
    hh = [r for r in rows if r["type"] == "human-human"]
    hs = [r for r in rows if r["type"] != "human-human"]
    for r in _spread(hh, n_per):
        f = MHHS / r["name"] / "final" / f"{r['name']}_face.mp4"
        if f.exists():
            out.append({"id": r["name"], "corpus": "mhhs_hh", "title": f"{r['name']}（{r['L']}・{r['R']}）",
                        "title_en": f"{r['name']} ({r['L']}, {r['R']})", "inputs": [str(f)]})
    for r in _spread(hs, n_per):
        f = MHHS / r["name"] / "final" / f"{r['name']}.mp4"
        if f.exists():
            out.append({"id": r["name"], "corpus": "mhhs_hs", "title": f"{r['name']}（{r['R']}）",
                        "title_en": f"{r['name']} ({r['R']})", "inputs": [str(f)]})
    return out


def _tabidachi(n_per):
    files = sorted(glob.glob(str(TABIDACHI / "processed" / "mp4" / "*.mp4")))
    groups = {"1": ("大人", "adult"), "2": ("高齢者", "elderly"), "3": ("子ども", "child")}   # (ja, en)
    out = []
    for g, (ja, en) in groups.items():                   # the same number per speaker group (at least 1)
        fs = [f for f in files if Path(f).name.startswith(g)]
        for f in _spread(fs, max(1, n_per // len(groups))):
            sid = Path(f).stem
            out.append({"id": f"tabidachi_{sid}", "corpus": "tabidachi", "title": f"{sid}（{ja}）",
                        "title_en": f"{sid} ({en})", "inputs": [f]})
    return out


def _seamless(n_per):
    pairs = defaultdict(list)
    for f in glob.glob(str(SEAMLESS / "test" / "*" / "*" / "*.mp4")):
        m = re.match(r"(V\d+_S\d+_I\d+)_P(\d+)\.mp4$", Path(f).name)
        if m:
            pairs[m.group(1)].append(f)
    keys = sorted(k for k, v in pairs.items() if len(v) == 2)
    out = []
    for k in _spread(keys, n_per):
        fs = sorted(pairs[k], key=lambda p: Path(p).name)
        out.append({"id": f"seamless_{k}", "corpus": "seamless", "title": k, "title_en": k, "inputs": fs})
    return out


def _spread(items, n):
    """n items evenly spaced over the whole list (so they are not all from the first sessions)."""
    if len(items) <= n:
        return list(items)
    return [items[int(i * len(items) / n)] for i in range(n)]


class SampleStore:
    """The list of samples and the state of their conversion (background threads, ``workers`` at a time)."""

    def __init__(self, cache_dir: str | Path, n_per: int = 3, start: float = 60.0, duration: float = 180.0,
                 workers: int = 2):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.start, self.duration = start, duration
        self.items = {s["id"]: s for s in discover(n_per)}
        self.state: dict[str, str] = {}
        self.error: dict[str, str] = {}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="sample")
        for sid in self.items:
            if self.path(sid).exists():
                self.state[sid] = "ready"

    def path(self, sid: str) -> Path:
        return self.dir / f"{sid}.mp4"

    def listing(self) -> list[dict]:
        return [{"id": s["id"], "corpus": s["corpus"], "corpus_ja": CORPUS_JA[s["corpus"]],
                 "corpus_en": CORPUS_EN[s["corpus"]], "title": s["title"], "title_en": s.get("title_en", s["title"]),
                 "state": self.state.get(s["id"], "none"), "error": self.error.get(s["id"])}
                for s in self.items.values()]

    def prepare(self, sid: str) -> str:
        if sid not in self.items:
            raise KeyError(sid)
        with self.lock:
            st = self.state.get(sid, "none")
            if st in ("ready", "preparing"):
                return st
            self.state[sid] = "preparing"
        self.pool.submit(self._convert, sid)
        return "preparing"

    def prepare_all(self):
        for sid in self.items:
            self.prepare(sid)

    def _convert(self, sid: str):
        s = self.items[sid]
        out = self.path(sid)
        tmp = out.with_suffix(".tmp.mp4")
        cmd = ["ffmpeg", "-v", "error", "-y"]
        for f in s["inputs"]:
            cmd += ["-ss", str(self.start), "-t", str(self.duration), "-i", f]
        # make pixels square (Seamless V01 stores 2160x2160 pixels displayed at a 9:16 aspect ratio)
        square = "scale='trunc(iw*sar/2)*2':ih,setsar=1,"
        if len(s["inputs"]) == 2:          # put the two people side by side and mix the audio
            # Seamless videos are often portrait and show the whole body: keep only the top 55% (with the face)
            # when portrait, to make the face larger
            top = "crop=iw:'if(gt(ih,iw),ih*0.55,ih)':0:0," if s["corpus"] == "seamless" else ""
            fc = (f"[0:v]{square}{top}scale=-2:720,setsar=1[a];[1:v]{square}{top}scale=-2:720,setsar=1[b];"
                  "[a][b]hstack=inputs=2[v];[0:a][1:a]amix=inputs=2:normalize=0[au]")
            cmd += ["-filter_complex", fc, "-map", "[v]", "-map", "[au]"]
        else:
            cmd += ["-vf", f"{square}scale=-2:'min(720,ih)'", "-map", "0:v:0", "-map", "0:a:0?"]
        cmd += ["-r", "25", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "-threads", "4", str(tmp)]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            os.replace(tmp, out)
            st, err = "ready", None
        except subprocess.CalledProcessError as e:
            st, err = "error", (e.stderr or "")[-500:]
            tmp.unlink(missing_ok=True)
        with self.lock:
            self.state[sid] = st
            if err:
                self.error[sid] = err
