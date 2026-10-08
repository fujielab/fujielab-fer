"""符号化のしかた（特徴の名前）ごとに、学習に使っていない話者で「情報が残っているか」と「個人性が漏れていないか」を測る。

    python facefeat/eval_round.py --feats paraling_t,paraling_t_rb60,enc:<runs>/codec_t,enc:<runs>/codec_t@2

- 復元: 特徴（25 Hz）から (1) の正規化したベクトル（基準を引かない元の値）を線形（リッジ回帰）に復元する。検証の分割で
  当てはめ、評価の分割で群ごとの相関を測る（5 フレームおき、顔があるフレーム）。``rb`` の特徴も元の値を当てるので、
  基準の引き算で消えた「状態」の情報の分だけ下がる。
- 個人性: 2 秒の窓の平均から話者を当てる（probe_identity.py と同じやり方）。MHHS の検証・評価の 12 人（別のセッション）と
  Seamless の評価の 97 人（別の会話）。偶然の正解率は 1/12・1/97。

特徴の名前は probe_identity.py と同じ。``enc:<run>@k`` は、codec なら使うコードブックの数、hubert なら層の番号。
結果は ``--out``（jsonl）に足していく。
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
sys.path.insert(0, str(ROOT / "facefeat"))
sys.path.insert(0, str(ROOT / "src"))
import data  # noqa: E402
from probe_identity import session_of, windows  # noqa: E402
from train_seq import GROUP_SLICES  # noqa: E402

OUT = Path("/autofs/diamond5/share/users/fujie/work/fujielab-fer-data/eval/round1.jsonl")


def feats(f, name):
    if name.startswith("enc:"):
        import encoders

        run, _, k = name[4:].partition("@")
        return encoders.encode_file(run, f, int(k) if k else None)
    from probe_identity import frame_feats

    return frame_feats(f, name)


def base_model(name):
    if name.startswith("enc:"):
        import encoders

        return encoders.load(name[4:].partition("@")[0])[1]["model"]
    return name.split("_")[1]


def target(f, m):
    from fujielab_fer.features import Normalizer

    x, v = data.load_paraling(f, m)
    return Normalizer.default(m)(x), v


def speaker_probe(W):
    """W: {(コーパス, 話者): [(セッション, 窓 [n,d])]} → 正解率（話者ごとに最後のセッションを評価に）。"""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    spks = sorted(s for s, l in W.items() if len({ss for ss, _ in l}) >= 2)
    Xtr, ytr, Xte, yte = [], [], [], []
    for i, s in enumerate(spks):
        test_sess = sorted({ss for ss, _ in W[s]})[-1]
        for ss, w in W[s]:
            if len(w):
                (Xte if ss == test_sess else Xtr).append(w)
                (yte if ss == test_sess else ytr).append(np.full(len(w), i))
    Xtr, ytr, Xte, yte = map(np.concatenate, (Xtr, ytr, Xte, yte))
    steps = [StandardScaler()] + ([PCA(128, random_state=0)] if Xtr.shape[1] > 128 else [])
    clf = make_pipeline(*steps, LogisticRegression(max_iter=2000, C=1.0))
    clf.fit(Xtr, ytr)
    return round(100 * float((clf.predict(Xte) == yte).mean()), 1), len(spks)


def self_decode(run, n_q, files):
    """codec 自身の復号器で戻したものと、モデルの入力（rb の版は基準を引いた値）との相関（評価の分割）。"""
    import encoders

    P, Y = [], []
    for f, meta in files:
        if meta["split"] != "test":
            continue
        rec, z, v = encoders.decode_file(run, f, n_q)
        P.append(rec[v])
        Y.append(z[v])
    P, Y = np.concatenate(P), np.concatenate(Y)
    pc, tc = P - P.mean(0), Y - Y.mean(0)
    r = (pc * tc).sum(0) / (np.sqrt((pc ** 2).sum(0) * (tc ** 2).sum(0)) + 1e-8)
    out = {f"dec_r_{g}": round(float(r[s].mean()), 3) for g, s in GROUP_SLICES.items()}
    out["dec_r_all"] = round(float(r.mean()), 3)
    return out


def evaluate(name, files, stride=5, lam=1.0):
    m = base_model(name)
    Z = {"dev": [], "test": []}
    Y = {"dev": [], "test": []}
    W = {"mhhs": collections.defaultdict(list), "seamless": collections.defaultdict(list)}
    for f, meta in files:
        z, v = feats(f, name)
        y, _ = target(f, m)
        T = min(len(z), len(y))
        z, v, y = z[:T], v[:T], y[:T]
        sp = meta["split"]
        idx = np.flatnonzero(v)[::stride]
        Z[sp].append(z[idx].astype(np.float32))
        Y[sp].append(y[idx])
        c = "mhhs" if meta["corpus"].startswith("mhhs") else meta["corpus"]
        if c == "mhhs" or (c == "seamless" and sp == "test"):
            W[c][meta["speaker"]].append((session_of(meta), windows(z, v)))
    Zd, Yd, Zt, Yt = (np.concatenate(Z["dev"]), np.concatenate(Y["dev"]), np.concatenate(Z["test"]),
                      np.concatenate(Y["test"]))
    mu, sd = Zd.mean(0), Zd.std(0) + 1e-6
    A = np.c_[(Zd - mu) / sd, np.ones(len(Zd))].astype(np.float64)
    Wr = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Yd)
    P = np.c_[(Zt - mu) / sd, np.ones(len(Zt))] @ Wr
    pc, tc = P - P.mean(0), Yt - Yt.mean(0)
    r = (pc * tc).sum(0) / (np.sqrt((pc ** 2).sum(0) * (tc ** 2).sum(0)) + 1e-8)
    res = {"feature": name, "dim": int(Zd.shape[1])}
    res.update({f"r_{g}": round(float(r[s].mean()), 3) for g, s in GROUP_SLICES.items()})
    res["r_all"] = round(float(r.mean()), 3)
    if name.startswith("enc:"):
        import encoders

        run, _, k = name[4:].partition("@")
        if encoders.load(run)[1]["arch"] == "codec":
            res.update(self_decode(run, int(k) if k else None, files))
    for c in ("mhhs", "seamless"):
        acc, n = speaker_probe(W[c])
        res[f"id_{c}"], res[f"id_{c}_chance"] = acc, round(100 / n, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    files = [(f, {**m, "split": sp}) for sp in ("dev", "test") for f, m in data.list_files(splits=(sp,))]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for name in a.feats.split(","):
        t0 = time.time()
        r = evaluate(name, files)
        r["sec"] = round(time.time() - t0)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        with open(a.out, "a") as fo:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
