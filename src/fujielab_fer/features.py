"""対話に使う顔の特徴（パラ言語的な情報: 表情・頭の動き・視線）のベクトル化と正規化（顔の特徴抽出器の (1)）。

個人性の強い出力（メッシュ・68 点の形）は使わない。1 フレームのベクトル（既定 86 次元）:

| 群 | 次元 | 変換 |
|---|---|---|
| ``emo`` | 7 | 表情の対数確率（log-softmax） |
| ``va`` | 2 | valence・arousal（-1〜1 のまま） |
| ``au`` | 20 | AU の有無の確率の logit（0.001〜0.999 に切る） |
| ``bs`` | 52 | ブレンドシェイプの logit（同上） |
| ``rot`` | 3 | 頭の回転（pitch・yaw・roll、ラジアン、py-feat の Fex と同じ向き） |
| ``gaze`` | 2 | 視線（pitch・yaw、ラジアン、Fex と同じ向き） |
| ``pos`` | 3 | （任意）頭の位置（モデルの tvec。カメラとの距離・位置に依存するので既定では入れない） |

これを、大量の対話の動画で求めた平均・標準偏差（``assets/paraling_stats_<model>.json``）で正規化する。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ._pyfeat_v2 import AU_NAMES, BLENDSHAPE_NAMES, EMOTION_NAMES

ASSETS = Path(__file__).parent / "assets"
GROUPS = {
    "emo": [f"emo_{n}" for n in EMOTION_NAMES],
    "va": ["valence", "arousal"],
    "au": [f"au_{n}" for n in AU_NAMES],
    "bs": [f"bs_{n}" for n in BLENDSHAPE_NAMES],
    "rot": ["head_pitch", "head_yaw", "head_roll"],
    "gaze": ["gaze_pitch", "gaze_yaw"],
    "pos": ["head_x", "head_y", "head_z"],
}
DEFAULT_GROUPS = ("emo", "va", "au", "bs", "rot", "gaze")


def feature_names(groups=DEFAULT_GROUPS) -> list[str]:
    return [n for g in groups for n in GROUPS[g]]


def _logit(p, eps=1e-3):
    p = np.clip(np.asarray(p, np.float32), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def _log_softmax(x):
    x = np.asarray(x, np.float32)
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def paraling_raw(au, emo, va, pose, gaze, bs, groups=DEFAULT_GROUPS, emo_is_prob: bool = False) -> np.ndarray:
    """モデルの出力（[..., 次元]）→ 正規化する前のベクトル [..., D]。

    au [...,20] 確率・emo [...,7]（logit、``emo_is_prob`` なら確率）・va [...,2]・pose [...,6]（モデルの生の値: rvec 3 ＋
    tvec 3、y 軸下向きのカメラ座標）・gaze [...,2]（モデルの生の値: yaw・pitch、下向きが正）・bs [...,52] 確率。
    向きは recognizer.decode（py-feat の Detectorv2）と同じに直す。
    """
    pose = np.asarray(pose, np.float32)
    gaze = np.asarray(gaze, np.float32)
    parts = {
        "emo": np.log(np.clip(np.asarray(emo, np.float32), 1e-6, 1.0)) if emo_is_prob else _log_softmax(emo),
        "va": np.asarray(va, np.float32),
        "au": _logit(au),
        "bs": _logit(bs),
        "rot": np.stack([-pose[..., 0], pose[..., 1], -pose[..., 2]], -1),     # pitch（上が正）・yaw・roll
        "gaze": np.stack([-gaze[..., 1], gaze[..., 0]], -1),                     # pitch（上が正）・yaw
        "pos": pose[..., 3:6],
    }
    return np.concatenate([parts[g] for g in groups], -1).astype(np.float32)


def paraling_from_raw_output(raw, groups=DEFAULT_GROUPS) -> np.ndarray:
    """``engine.RawOutput``（N 顔）→ [N, D]。"""
    return paraling_raw(raw.au, raw.emotion, raw.va, raw.pose, raw.gaze, raw.blendshapes, groups, emo_is_prob=True)


class Normalizer:
    """平均・標準偏差で正規化する（±``clip`` 標準偏差に切る）。``stats`` は ``fit`` の出力か、その JSON のパス。"""

    def __init__(self, stats: dict | str | Path, clip: float = 5.0):
        if not isinstance(stats, dict):
            stats = json.loads(Path(stats).read_text())
        self.stats = stats
        self.names = stats["names"]
        self.mean = np.asarray(stats["mean"], np.float32)
        self.std = np.asarray(stats["std"], np.float32)
        self.clip = clip

    @classmethod
    def default(cls, model: str = "t", groups=DEFAULT_GROUPS) -> Normalizer:
        """同梱の係数（``model``: "t" = py-feat v28、"n" = nano）。``groups`` の分だけを取り出す。"""
        st = json.loads((ASSETS / f"paraling_stats_{model}.json").read_text())
        want = feature_names(groups)
        idx = [st["names"].index(n) for n in want]
        return cls({**st, "names": want, "mean": [st["mean"][i] for i in idx], "std": [st["std"][i] for i in idx]})

    def __call__(self, x: np.ndarray) -> np.ndarray:
        z = (np.asarray(x, np.float32) - self.mean) / self.std
        return np.clip(z, -self.clip, self.clip) if self.clip else z

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(z, np.float32) * self.std + self.mean

    @staticmethod
    def fit(x: np.ndarray, names: list[str], weights: np.ndarray | None = None, **info) -> dict:
        """x [N, D]（重み付きの平均・標準偏差）→ JSON にできる dict。"""
        w = np.ones(len(x), np.float64) if weights is None else np.asarray(weights, np.float64)
        w = w / w.sum()
        mean = (x * w[:, None]).sum(0)
        std = np.sqrt((((x - mean) ** 2) * w[:, None]).sum(0))
        std = np.maximum(std, 1e-3)
        return {"names": names, "mean": mean.tolist(), "std": std.tolist(), **info}


class RunningBaseline:
    """因果的な基準の引き算: 過去の指数移動平均（時定数 ``tau`` 秒）を引いて、「その人の普段の顔」からの変化だけを残す。

    個人性（その人の普段の目の開き・眉の位置など）を減らすための任意の前処理。表情の「状態」の情報も一部消える。
    ``warmup`` 秒までは、それまでの平均（累積平均）を使う。顔が無いフレームでは更新しない。
    """

    def __init__(self, dim: int, rate: float = 25.0, tau: float = 60.0, warmup: float = 5.0):
        self.alpha = 1.0 / (tau * rate)
        self.n_warm = int(warmup * rate)
        self.mean = np.zeros(dim, np.float32)
        self.n = 0

    def reset(self):
        self.mean[:] = 0
        self.n = 0

    def step(self, x: np.ndarray, valid: bool = True) -> np.ndarray:
        if valid:
            self.n += 1
            a = max(self.alpha, 1.0 / self.n) if self.n <= max(self.n_warm, int(1 / self.alpha)) else self.alpha
            self.mean += a * (np.asarray(x, np.float32) - self.mean)
        return np.asarray(x, np.float32) - self.mean

    def apply(self, x: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
        """系列 [T, D] にまとめて掛ける（``step`` を順に呼ぶのと同じ結果。状態は引き継ぐ）。"""
        from scipy.signal import lfilter

        x = np.asarray(x, np.float32)
        v = np.ones(len(x), bool) if valid is None else np.asarray(valid, bool)
        if not len(x):
            return x
        xv = x[v].astype(np.float64)
        n0 = max(self.n_warm, int(1 / self.alpha))
        means = np.empty_like(xv)
        k = 0
        n, m = self.n, self.mean.astype(np.float64).copy()
        if n < n0 and len(xv):                         # 立ち上がり: 累積平均
            k = min(len(xv), n0 - n)
            cs = np.cumsum(xv[:k], 0) + m * n
            means[:k] = cs / (n + np.arange(1, k + 1))[:, None]
            m, n = means[k - 1].copy(), n + k
        if k < len(xv):                                # その後: 指数移動平均 m_t = (1-a) m_{t-1} + a x_t
            a = self.alpha
            zi = ((1 - a) * m)[None, :]
            means[k:] = lfilter([a], [1, -(1 - a)], xv[k:], axis=0, zi=zi)[0]
            m, n = means[-1].copy(), n + len(xv) - k
        self.mean, self.n = m.astype(np.float32), n
        full = np.empty_like(x, dtype=np.float64)
        idx = np.flatnonzero(v)
        # 顔が無いフレームは直前の平均（最初なら 0 = 正規化した値の平均）
        last = np.maximum.accumulate(np.where(v, np.arange(len(x)), -1))
        pos = np.searchsorted(idx, last)
        full[:] = np.where((last >= 0)[:, None], means[np.clip(pos, 0, max(len(idx) - 1, 0))] if len(idx) else 0, 0)
        return (x - full).astype(np.float32)
