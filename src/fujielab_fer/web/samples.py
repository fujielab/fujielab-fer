"""Web デモの「動画」の入力: 研究室のコーパスから選んだ対話の動画を、ブラウザで再生できる形に変換して置く。

- MHHS 人同士: ``final/<名前>_face.mp4``（2 人の顔が左右に並ぶ、音声付き）
- MHHS 人とシステム: ``final/<名前>.mp4``（左がエージェント、右が人）
- Tabidachi: ``processed/mp4/<id>.mp4``（Zoom の画面。大人・高齢者・子どもから 1 本ずつ）
- Seamless（評価の分割）: 同じ会話（S・I が同じ）の 2 人の動画（縦長なら上の 55%。全身が映るため）を左右に並べ、音声を混ぜる

変換: 先頭から ``start`` 秒の位置の ``duration`` 秒を、H.264（8 bit、yuv420p）・高さ 720・AAC にする（Seamless は 10 bit で
ブラウザが再生できないため。大きな動画を送らないためでもある）。結果は ``cache_dir/<id>.mp4``（作り直さない）。
変換は裏のスレッドで行い、状態（ready・preparing・error）を返す。コーパスのある共有ストレージが見えないマシンでは空の一覧になる。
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
CORPUS_JA = {"mhhs_hh": "MHHS 人同士", "mhhs_hs": "MHHS 人とシステム", "tabidachi": "Tabidachi", "seamless": "Seamless"}


def discover(n_per: int = 3) -> list[dict]:
    """コーパスごとに ``n_per`` 本（決まった選び方）。{"id", "corpus", "title", "inputs": [パス]}。"""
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
    rows = [r for r in csv.DictReader(open(MHHS / "sessions.tsv"), delimiter="\t") if r["verdict"] == "採用"]
    out = []
    hh = [r for r in rows if r["type"] == "human-human"]
    hs = [r for r in rows if r["type"] != "human-human"]
    for r in _spread(hh, n_per):
        f = MHHS / r["name"] / "final" / f"{r['name']}_face.mp4"
        if f.exists():
            out.append({"id": r["name"], "corpus": "mhhs_hh", "title": f"{r['name']}（{r['L']}・{r['R']}）",
                        "inputs": [str(f)]})
    for r in _spread(hs, n_per):
        f = MHHS / r["name"] / "final" / f"{r['name']}.mp4"
        if f.exists():
            out.append({"id": r["name"], "corpus": "mhhs_hs", "title": f"{r['name']}（{r['R']}）", "inputs": [str(f)]})
    return out


def _tabidachi(n_per):
    files = sorted(glob.glob(str(TABIDACHI / "processed" / "mp4" / "*.mp4")))
    groups = {"1": "大人", "2": "高齢者", "3": "子ども"}
    out = []
    for g, ja in groups.items():                         # 話者の層ごとに同じ数（最低 1 本）
        fs = [f for f in files if Path(f).name.startswith(g)]
        for f in _spread(fs, max(1, n_per // len(groups))):
            sid = Path(f).stem
            out.append({"id": f"tabidachi_{sid}", "corpus": "tabidachi", "title": f"{sid}（{ja}）", "inputs": [f]})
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
        out.append({"id": f"seamless_{k}", "corpus": "seamless", "title": k, "inputs": fs})
    return out


def _spread(items, n):
    """並びの全体から等間隔に n 個（先頭のセッションばかりにならないように）。"""
    if len(items) <= n:
        return list(items)
    return [items[int(i * len(items) / n)] for i in range(n)]


class SampleStore:
    """サンプルの一覧と、変換（裏のスレッド、同時に ``workers`` 本）の状態。"""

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
        return [{"id": s["id"], "corpus": s["corpus"], "corpus_ja": CORPUS_JA[s["corpus"]], "title": s["title"],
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
        # 画素を正方形に直す（Seamless の V01 は 2160×2160 の画素を縦横比 9:16 で表示する動画）
        square = "scale='trunc(iw*sar/2)*2':ih,setsar=1,"
        if len(s["inputs"]) == 2:          # 2 人を左右に並べ、音声を混ぜる
            # Seamless は全身が映る縦長の動画が多いので、縦長なら上の 55%（顔が入る）だけにして顔を大きくする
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
