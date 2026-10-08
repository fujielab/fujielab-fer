"""時系列のモデル（(3) の時間の符号化器・(4) のトークナイザ）の学習データ: (1) の正規化したベクトルの 25 Hz の系列。

    python facefeat/seqdata.py build --model t      # → <cache>/paraling_t_{train,dev,test}.npz

分割ごとに全ファイルを 1 つにまとめる（x [N,86] float16・valid [N]・ファイルの区切り・話者の番号・コーパスの番号）。
学習のときは、ここから ``win`` フレーム（既定 250 = 10 秒）の窓を、顔があるフレームが半分以上あるところから取る。
顔が無いフレームは x = 0（正規化した値の平均）とし、valid を入力の 1 次元として渡す（損失は valid のフレームだけ）。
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
    """``baseline`` > 0: 因果的な基準の引き算（時定数 秒、features.RunningBaseline）をファイルごとに掛けた版を作る。"""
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
    print(f"{p}: {len(files)} 本、{starts[-1]} フレーム（{starts[-1] / 25 / 3600:.1f} 時間）", flush=True)
    return p


class SeqSet:
    """キャッシュ → 窓を取り出す。``speaker_index`` で話者を通し番号にする（学習の分割の話者だけ。他は -1）。"""

    def __init__(self, path, win: int = 250, min_valid: float = 0.5, speaker_index: dict | None = None):
        d = np.load(path)
        self.x, self.valid, self.starts = d["x"], d["valid"], d["starts"]
        self.speaker, self.corpus, self.names = d["speaker"], d["corpus"], list(d["names"])
        self.win = win
        if speaker_index is None:
            speaker_index = {s: i for i, s in enumerate(sorted(set(self.speaker.tolist())))}
        self.speaker_index = speaker_index
        # 窓の候補: ファイルの中で、顔が半分以上ある窓の先頭（1 秒刻み）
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
        """候補の番号の配列 → (x [B,win,D] float32, valid [B,win], speaker [B])。``jitter`` で先頭を ±12 フレームずらす。"""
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
    b.add_argument("--baseline", type=float, default=0.0, help="因果的な基準の引き算の時定数（秒、0 = なし）")
    a = ap.parse_args()
    for s in a.splits.split(","):
        build(a.model, s, baseline=a.baseline)


if __name__ == "__main__":
    main()
