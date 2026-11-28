"""Real-time face feature stream (input for multimodal dialogue systems / VAP).

Camera fps varies, so per-frame recognition results (``FaceResult``) are aligned to a 25 Hz grid and then turned into
the normalized (1) vectors (``features``). Optionally, causal baseline subtraction (``RunningBaseline``) and a trained
time-series model (the (4b) tokenizer, ``CodecStream``) are applied. Everything is causal (the value at grid time t
depends only on observations up to t and the first observation after t; the delay is at most one camera frame).

    fs = FaceFeatureStream(model="t")                    # normalization coefficients of the base model (t = py-feat v28, n = nano)
    for t, frame in camera:                              # t: seconds (time.monotonic() etc.)
        faces = sess(frame)
        for fr in fs.push(t, faces[0] if faces else None):
            fr.t, fr.z, fr.valid                         # one 25 Hz frame (z: [86] normalized values, 0 when no face)

    codec = CodecStream.load("<run dir>/last.pt")
    for fr in fs.push(...):
        out = codec.push(fr.z, fr.valid)                 # every 2 frames: token ([n_q]) and reconstruction [2,86]
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import DEFAULT_GROUPS, GROUPS, Normalizer, RunningBaseline, feature_names


def paraling_from_face(f, groups=DEFAULT_GROUPS) -> np.ndarray:
    """``FaceResult`` -> unnormalized (1) vector (same values as features.paraling_raw)."""
    p = f.head_pose                                     # (pitch, roll, yaw)
    parts = {
        "emo": np.log(np.clip(np.asarray(f.emotion_probs, np.float32), 1e-6, 1.0)),
        "va": np.array([f.valence, f.arousal], np.float32),
        "au": _logit(f.au_probs),
        "bs": _logit(f.blendshape_values),
        "rot": np.array([p[0], p[2], p[1]], np.float32),   # (pitch, yaw, roll)
        "gaze": np.asarray(f.gaze, np.float32),
    }
    return np.concatenate([parts[g] for g in groups]).astype(np.float32)


def _logit(p, eps=1e-3):
    p = np.clip(np.asarray(p, np.float32), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def paraling_to_dict(x: np.ndarray, groups=DEFAULT_GROUPS) -> dict:
    """Unnormalized (1) vector [D] -> readable values (probabilities, angles). For displaying reconstructions."""
    out, i = {}, 0
    for g in groups:
        n = len(GROUPS[g])
        v = np.asarray(x[i:i + n], np.float64)
        i += n
        if g == "emo":
            e = np.exp(v - v.max())
            out["emotion"] = (e / e.sum()).tolist()
        elif g in ("au", "bs"):
            out[{"au": "au", "bs": "blendshapes"}[g]] = (1 / (1 + np.exp(-v))).tolist()
        elif g == "va":
            out["va"] = np.clip(v, -1, 1).tolist()
        elif g == "rot":
            out["rot"] = v.tolist()                    # (pitch, yaw, roll) radians
        else:
            out[g] = v.tolist()
    return out


@dataclass
class FeatureFrame:
    t: float               # grid time (s)
    index: int             # grid index (from the start of the stream)
    z: np.ndarray          # [D] normalized values (after subtraction in the baseline-subtracted variant). 0 when no face
    valid: bool
    z_norm: np.ndarray     # [D] normalized-only values (before baseline subtraction)


class FaceFeatureStream:
    """Per-frame results -> normalized (1) vectors at 25 Hz.

    The value at grid time t_k = t0 + k / rate is the observation closest to t_k (of the two before and after t_k). If
    that observation is more than ``max_hold`` s away, the frame is treated as no face. If observations are more than
    ``max_gap`` s apart, the grid is re-aligned without filling the gap.
    If ``baseline_tau`` (s) is given, causal baseline subtraction is applied.
    """

    def __init__(self, model: str = "t", groups=DEFAULT_GROUPS, rate: float = 25.0, baseline_tau: float | None = None,
                 max_hold: float = 0.2, max_gap: float = 2.0, normalizer: Normalizer | None = None):
        self.norm = normalizer or Normalizer.default(model, groups)
        self.groups, self.rate, self.max_hold, self.max_gap = groups, rate, max_hold, max_gap
        self.names = feature_names(groups)
        self.baseline = RunningBaseline(len(self.names), rate, baseline_tau) if baseline_tau else None
        self.reset()

    def reset(self):
        self.t0 = None
        self.k = 0                       # next grid index to emit
        self.prev = None                 # (time, normalized values or None)
        if self.baseline is not None:
            self.baseline.reset()

    def push(self, t: float, face=None) -> list[FeatureFrame]:
        """Observation at time ``t`` (the face's ``FaceResult``, or None) -> list of newly finalized grid frames."""
        x = self.norm(paraling_from_face(face, self.groups)) if face is not None else None
        if self.t0 is None:
            self.t0 = t
        elif self.prev is not None and t - self.prev[0] > self.max_gap:
            # long stall (initial setup, connection drop, etc.): do not fill the gap with no-face frames; re-align the grid to now
            self.t0 = t - self.k / self.rate
            self.prev = None
        out = []
        while True:
            tk = self.t0 + self.k / self.rate
            if tk > t:
                break
            cands = [(abs(t - tk), x)]
            if self.prev is not None:
                cands.append((abs(tk - self.prev[0]), self.prev[1]))
            d, v = min(cands, key=lambda c: c[0])
            valid = v is not None and d <= self.max_hold
            zn = v if valid else np.zeros(len(self.names), np.float32)
            z = zn
            if self.baseline is not None:
                z = self.baseline.step(zn, valid) if valid else np.zeros_like(zn)
            out.append(FeatureFrame(tk, self.k, z.astype(np.float32), bool(valid), zn.astype(np.float32)))
            self.k += 1
        self.prev = (t, x)
        return out


class CodecStream:
    """Apply the (4b) tokenizer (``seqmodels.FaceCodec``) to the stream. Every 2 frames (1 token), re-run the latest
    ``context`` frames and return the newest token and the reconstruction of those 2 frames (the model is causal, so
    the values match running the whole sequence at once, within the context length)."""

    def __init__(self, net, info: dict, device: str = "cpu", context: int = 512):
        import torch

        self.torch = torch
        self.net = net.to(device).eval()
        self.info, self.device, self.context = info, device, context
        self.n_q = info["n_q"]
        self.buf: deque = deque()
        self.count = 0

    @classmethod
    def load(cls, path: str | Path, device: str | None = None, context: int = 512) -> CodecStream:
        """A train_seq.py run dir or ``last.pt``, an exported ``model.safetensors``, or an HF repository (see ``dialogue``)."""
        from .dialogue import FaceTokenizer

        return FaceTokenizer.load(path, device).stream(context)

    def reset(self):
        self.buf.clear()
        self.count = 0

    def push(self, z: np.ndarray, valid: bool, n_q: int | None = None):
        """One 25 Hz frame -> {"codes": [n_q], "rec": [2, D]} once a token is finalized, otherwise None."""
        out = self.push_many([z], [valid], n_q)
        return out[0] if out else None

    def push_many(self, zs, valids, n_q: int | None = None) -> list[dict]:
        """Several 25 Hz frames at once -> the tokens they finalize (same as calling ``push`` for each frame, but the
        model runs once: each token still sees up to ``context`` frames of history)."""
        k = 0
        for z, v in zip(zs, valids):
            self.buf.append(np.concatenate([z, [1.0 if v else 0.0]]).astype(np.float32))
            self.count += 1
            k += self.count % 2 == 0
        if k == 0:
            return []
        k = min(k, self.context // 2)                  # tokens older than one context are dropped
        keep = self.context + 2 * (k - 1) + self.count % 2
        while len(self.buf) > keep:                    # keep an even-indexed frame (token boundary) at the head
            self.buf.popleft()
            self.buf.popleft()
        frames = list(self.buf)[:len(self.buf) - self.count % 2]   # up to the last finalized token
        torch = self.torch
        x = torch.from_numpy(np.stack(frames))[None].to(self.device)
        # the model amplifies TF32 rounding errors in convolutions (results change with segmentation), so disable TF32 here only
        with torch.no_grad(), torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            lat = self.net.encode_latent(x).float()
            q, codes, _ = self.net.rvq(lat, n_q or self.n_q)
            rec = self.net.decode_latent(q)[0, -2 * k:].float().cpu().numpy()
        codes = codes[0, -k:].cpu().numpy()
        return [{"codes": codes[j].tolist(), "rec": rec[2 * j:2 * j + 2]} for j in range(k)]
