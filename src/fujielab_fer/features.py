"""Vectorization and normalization of face features for dialogue (paralinguistic information: expression, head
motion, gaze) (part (1) of the face feature extractor).

Outputs with strong identity information (mesh, 68-point shape) are not used. Per-frame vector (86 dims by default):

| group | dims | transform |
|---|---|---|
| ``emo`` | 7 | expression log-probabilities (log-softmax) |
| ``va`` | 2 | valence, arousal (kept in -1 to 1) |
| ``au`` | 20 | logit of AU occurrence probabilities (clipped to 0.001-0.999) |
| ``bs`` | 52 | blendshape logits (same as above) |
| ``rot`` | 3 | head rotation (pitch, yaw, roll; radians; same orientation as py-feat's Fex) |
| ``gaze`` | 2 | gaze (pitch, yaw; radians; same orientation as Fex) |
| ``pos`` | 3 | (optional) head position (the model's tvec; depends on distance/position relative to the camera, so excluded by default) |

This is normalized with the mean and standard deviation computed over a large set of dialogue videos
(``assets/paraling_stats_<model>.json``).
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
    """Model outputs ([..., dim]) -> unnormalized vector [..., D].

    au [...,20] probabilities, emo [...,7] (logits, or probabilities if ``emo_is_prob``), va [...,2], pose [...,6] (raw
    model values: rvec 3 + tvec 3, camera coordinates with y pointing down), gaze [...,2] (raw model values: yaw, pitch,
    positive downward), bs [...,52] probabilities.
    Orientations are converted to match recognizer.decode (py-feat's Detectorv2).
    """
    pose = np.asarray(pose, np.float32)
    gaze = np.asarray(gaze, np.float32)
    parts = {
        "emo": np.log(np.clip(np.asarray(emo, np.float32), 1e-6, 1.0)) if emo_is_prob else _log_softmax(emo),
        "va": np.asarray(va, np.float32),
        "au": _logit(au),
        "bs": _logit(bs),
        "rot": np.stack([-pose[..., 0], pose[..., 1], -pose[..., 2]], -1),     # pitch (up positive), yaw, roll
        "gaze": np.stack([-gaze[..., 1], gaze[..., 0]], -1),                     # pitch (up positive), yaw
        "pos": pose[..., 3:6],
    }
    return np.concatenate([parts[g] for g in groups], -1).astype(np.float32)


def paraling_from_raw_output(raw, groups=DEFAULT_GROUPS) -> np.ndarray:
    """``engine.RawOutput`` (N faces) -> [N, D]."""
    return paraling_raw(raw.au, raw.emotion, raw.va, raw.pose, raw.gaze, raw.blendshapes, groups, emo_is_prob=True)


class Normalizer:
    """Normalize with mean and std (clipped to +/-``clip`` std). ``stats`` is the output of ``fit`` or a path to its JSON."""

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
        """Bundled coefficients (``model``: "t" = py-feat v28, "n" = nano). Only the ``groups`` part is extracted."""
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
        """x [N, D] (weighted mean and std) -> JSON-serializable dict."""
        w = np.ones(len(x), np.float64) if weights is None else np.asarray(weights, np.float64)
        w = w / w.sum()
        mean = (x * w[:, None]).sum(0)
        std = np.sqrt((((x - mean) ** 2) * w[:, None]).sum(0))
        std = np.maximum(std, 1e-3)
        return {"names": names, "mean": mean.tolist(), "std": std.tolist(), **info}


class RunningBaseline:
    """Causal baseline subtraction: subtract an exponential moving average of the past (time constant ``tau`` s),
    keeping only the change from "this person's usual face".

    Optional preprocessing to reduce identity (the person's usual eye opening, brow position, etc.). Some information
    about expression "state" is also removed. Until ``warmup`` s, the mean so far (cumulative mean) is used. Frames
    without a face do not update it.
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
        """Apply to a whole sequence [T, D] (same result as calling ``step`` in order; state is carried over)."""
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
        if n < n0 and len(xv):                         # warm-up: cumulative mean
            k = min(len(xv), n0 - n)
            cs = np.cumsum(xv[:k], 0) + m * n
            means[:k] = cs / (n + np.arange(1, k + 1))[:, None]
            m, n = means[k - 1].copy(), n + k
        if k < len(xv):                                # after that: EMA m_t = (1-a) m_{t-1} + a x_t
            a = self.alpha
            zi = ((1 - a) * m)[None, :]
            means[k:] = lfilter([a], [1, -(1 - a)], xv[k:], axis=0, zi=zi)[0]
            m, n = means[-1].copy(), n + len(xv) - k
        self.mean, self.n = m.astype(np.float32), n
        full = np.empty_like(x, dtype=np.float64)
        idx = np.flatnonzero(v)
        # frames without a face use the previous mean (0 at the start = the mean of normalized values)
        last = np.maximum.accumulate(np.where(v, np.arange(len(x)), -1))
        pos = np.searchsorted(idx, last)
        full[:] = np.where((last >= 0)[:, None], means[np.clip(pos, 0, max(len(idx) - 1, 0))] if len(idx) else 0, 0)
        return (x - full).astype(np.float32)
