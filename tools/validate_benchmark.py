"""fujielab-db のベンチマークの集合を fujielab_fer で推論し直し、ベンチマークの py-feat（pyfeat_v2）の予測・指標と比べる。

    uv run python tools/validate_benchmark.py --corpora raf,affectnet

顔の枠はベンチマークのキャッシュ（SCRFD の共通の枠）をそのまま使う。出すもの: 表情の argmax の一致率、
確率・VA・AU の平均の差、7 表情の UA（ベンチマークと同じ定義: 7 表情の中の argmax、contempt の顔は除く）、VA の CCC。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
BENCH = Path("/autofs/diamond5/share/users/fujie/work/fujielab-db/benchmark/facial_expression")
sys.path.insert(0, str(BENCH))

from fujielab_fer.crop import crop_chips
from fujielab_fer.engine import MultitaskEngine

CANON = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "angry"]   # py-feat の順・ベンチマークの名前


def ua(labels, pred):
    rec = [np.mean(pred[labels == c] == c) for c in np.unique(labels)]
    return 100 * np.mean(rec)


def ccc(x, y):
    mx, my = x.mean(), y.mean()
    return 2 * np.cov(x, y, bias=True)[0, 1] / (x.var() + y.var() + (mx - my) ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="raf,affectnet")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--weights", default=None, help="表情のモデルの重み（省略時は py-feat v28。蒸留した生徒も可）")
    a = ap.parse_args()
    from ferbench import datasets as D  # ベンチマークのコード（コーパスの一覧・画像の読み込み）

    eng = MultitaskEngine(a.weights, device="cuda", compile=a.compile, max_batch=16)
    for corpus in a.corpora.split(","):
        df = D.load(corpus)
        bx = np.load(BENCH / f".cache/boxes/{corpus}.npz")
        pr = np.load(BENCH / f".cache/preds/{corpus}/pyfeat_v2.npz")
        key2box = dict(zip(bx["keys"], bx["box"]))
        key2i = {k: i for i, k in enumerate(pr["keys"])}
        df = df[df.key.isin(key2i)].reset_index(drop=True)
        t0 = time.time()
        outs = []
        for s in range(0, len(df), 16):
            rows = df.iloc[s:s + 16]
            chips = np.concatenate([crop_chips(D.load_image(r.src), [key2box[r.key]])[0] for r in rows.itertuples()])
            outs.append(eng.run(chips))
        emo = np.concatenate([o.emotion for o in outs])
        va = np.concatenate([o.va for o in outs])
        au = np.concatenate([o.au for o in outs])
        ri = np.array([key2i[k] for k in df.key])
        r_emo, r_va, r_au = pr["probs"][ri], pr["va"][ri], pr["au"][ri]
        print(f"\n== {corpus}（{len(df)} 顔、{time.time() - t0:.0f} s）")
        print(f"表情の argmax の一致 {100 * np.mean(emo.argmax(1) == r_emo.argmax(1)):.2f}%、"
              f"確率の |差| 平均 {np.abs(emo - r_emo).mean():.4f}、VA {np.abs(va - r_va).mean():.4f}、"
              f"AU {np.abs(au - r_au).mean():.4f}")
        lab = df.label.to_numpy()
        m = np.array([x in CANON for x in lab])
        L = np.array([CANON.index(x) for x in lab[m]])
        print(f"UA（7 表情）: fujielab_fer {ua(L, emo[m].argmax(1)):.2f} / ベンチマーク {ua(L, r_emo[m].argmax(1)):.2f}")
        if "valence" in df:
            g = df[["valence", "arousal"]].to_numpy(float)
            ok = np.isfinite(g).all(1) & (np.abs(g) <= 1).all(1)
            print("CCC V/A: fujielab_fer " + " / ".join(f"{ccc(va[ok, j], g[ok, j]):.3f}" for j in range(2))
                  + "、ベンチマーク " + " / ".join(f"{ccc(r_va[ok, j], g[ok, j]):.3f}" for j in range(2)))


if __name__ == "__main__":
    main()
