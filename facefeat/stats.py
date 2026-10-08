"""(1) の正規化の係数（平均・標準偏差）を、学習の分割の顔の特徴の時系列から求める。

    python facefeat/stats.py                 # → src/fujielab_fer/assets/paraling_stats_{t,n}.json

- 学習の分割（data.split_of）の、顔があるフレームを 5 フレームおき（0.2 秒）に集める
- コーパスごとの重みをそろえる（Seamless が量で大半を占めても、平均がそれに引っ張られないように）
- 全部の群（任意の ``pos`` も含む）について求め、使うときに ``Normalizer.default(groups=...)`` で取り出す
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "facefeat"))
import data  # noqa: E402
from fujielab_fer.features import GROUPS, Normalizer, feature_names  # noqa: E402

ALL = tuple(GROUPS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "src" / "fujielab_fer" / "assets"))
    a = ap.parse_args()
    files = data.list_files(splits=("train",))
    print(f"学習の分割: {len(files)} 本", flush=True)
    for model in ("t", "n"):
        xs, corpus = [], []
        for f, meta in files:
            x, v = data.load_paraling(f, model, ALL)
            x = x[v][:: a.stride]
            xs.append(x)
            corpus += [meta["corpus"].split("_")[0]] * len(x)       # mhhs_hh・mhhs_hs は mhhs にまとめる
        x = np.concatenate(xs)
        corpus = np.array(corpus)
        cnt = collections.Counter(corpus.tolist())
        w = np.array([1.0 / cnt[c] for c in corpus])
        st = Normalizer.fit(x, feature_names(ALL), w, model=model, frames=dict(cnt), stride=a.stride,
                            created=time.strftime("%Y-%m-%d"),
                            note="コーパスごとの重みをそろえた平均・標準偏差（学習の分割、顔があるフレーム）")
        p = Path(a.out) / f"paraling_stats_{model}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(st, ensure_ascii=False, indent=1))
        print(f"{p}: {len(x)} フレーム {dict(cnt)}", flush=True)


if __name__ == "__main__":
    main()
