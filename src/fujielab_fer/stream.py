"""実時間の顔の特徴の流れ（マルチモーダルの対話システム・VAP への入力用）。

カメラの fps はばらつくので、1 枚ごとの認識の結果（``FaceResult``）を 25 Hz の格子にそろえてから、(1) の正規化した
ベクトル（``features``）にする。任意で、因果的な基準の引き算（``RunningBaseline``）と、学習した時系列のモデル
（(4b) のトークナイザ ``CodecStream``）を掛ける。すべて因果的（格子の時刻 t の値は、t 以前の観測と、t を過ぎた
最初の観測だけで決まる。遅れは高々カメラの 1 フレーム）。

    fs = FaceFeatureStream(model="t")                    # 土台のモデル（t = py-feat v28、n = nano）の正規化の係数
    for t, frame in camera:                              # t: 秒（time.monotonic() など）
        faces = sess(frame)
        for fr in fs.push(t, faces[0] if faces else None):
            fr.t, fr.z, fr.valid                         # 25 Hz の 1 フレーム（z は [86] の正規化した値、顔なしは 0）

    codec = CodecStream.load("<run の dir>/last.pt")
    for fr in fs.push(...):
        out = codec.push(fr.z, fr.valid)                 # 2 フレームごとに、トークン（[n_q]）と復元 [2,86]
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import DEFAULT_GROUPS, GROUPS, Normalizer, RunningBaseline, feature_names


def paraling_from_face(f, groups=DEFAULT_GROUPS) -> np.ndarray:
    """``FaceResult`` → 正規化する前の (1) のベクトル（features.paraling_raw と同じ値）。"""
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
    """正規化する前の (1) のベクトル [D] → 読める値（確率・角度）。復元したものを表示するとき用。"""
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
            out["rot"] = v.tolist()                    # (pitch, yaw, roll) ラジアン
        else:
            out[g] = v.tolist()
    return out


@dataclass
class FeatureFrame:
    t: float               # 格子の時刻（秒）
    index: int             # 格子の番号（流れの始まりから）
    z: np.ndarray          # [D] 正規化した値（基準を引いた版なら引いた後）。顔なしは 0
    valid: bool
    z_norm: np.ndarray     # [D] 正規化しただけの値（基準を引く前）


class FaceFeatureStream:
    """1 枚ごとの結果 → 25 Hz の (1) の正規化したベクトル。

    格子の時刻 t_k = t0 + k / rate の値は、t_k に一番近い観測（t_k の前後の 2 つから）。その観測が ``max_hold`` 秒より
    離れていれば顔なしとする。観測の間が ``max_gap`` 秒より空いたら、間を埋めずに格子を合わせ直す。
    ``baseline_tau``（秒）を与えると、因果的な基準の引き算を掛ける。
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
        self.k = 0                       # 次に出す格子の番号
        self.prev = None                 # (時刻, 正規化した値 or None)
        if self.baseline is not None:
            self.baseline.reset()

    def push(self, t: float, face=None) -> list[FeatureFrame]:
        """時刻 ``t`` の観測（顔の ``FaceResult``、無ければ None）→ 新しく決まった格子のフレームのリスト。"""
        x = self.norm(paraling_from_face(face, self.groups)) if face is not None else None
        if self.t0 is None:
            self.t0 = t
        elif self.prev is not None and t - self.prev[0] > self.max_gap:
            # 長く止まっていた（初回の準備・通信の途切れなど）: 間を顔なしで埋めず、格子をいまの時刻に合わせ直す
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
    """(4b) のトークナイザ（``seqmodels.FaceCodec``）を流れに掛ける。2 フレーム（1 トークン）ごとに、
    直近 ``context`` フレームを通し直して、最新のトークンと、その 2 フレームの復元を返す（因果的なモデルなので、
    全体を一度に通したときと（文脈の長さの範囲で）同じ値）。"""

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
        """train_seq.py の ``last.pt``（または run の dir）。"""
        import torch

        from .seqmodels import FaceCodec

        p = Path(path)
        if p.is_dir():
            p = p / "last.pt"
        c = torch.load(p, map_location="cpu", weights_only=False)
        a = c["args"]
        if a.get("arch") != "codec":
            raise ValueError(f"{p}: codec ではない（{a.get('arch')}）")
        D = len(c["names"])
        net = FaceCodec(D + 1, D, n_q=a["n_q"], K=a["K"])
        net.load_state_dict(c["net"])
        tag = a.get("data") or f"paraling_{a['model']}"
        tau = float(tag.split("_rb")[1]) if "_rb" in tag else None
        info = {"model": a["model"], "baseline_tau": tau, "n_q": a["n_q"], "K": a["K"], "names": [str(n) for n in c["names"]],
                "path": str(p), "step": c.get("step"), "adv": a.get("adv")}
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return cls(net, info, device, context)

    def reset(self):
        self.buf.clear()
        self.count = 0

    def push(self, z: np.ndarray, valid: bool, n_q: int | None = None):
        """25 Hz の 1 フレーム → トークンが決まったら {"codes": [n_q], "rec": [2, D]}、まだなら None。"""
        torch = self.torch
        self.buf.append(np.concatenate([z, [1.0 if valid else 0.0]]).astype(np.float32))
        self.count += 1
        if self.count % 2:
            return None
        while len(self.buf) > self.context:            # 先頭は偶数の番号のフレーム（トークンの区切り）に保つ
            self.buf.popleft()
            self.buf.popleft()
        x = torch.from_numpy(np.stack(self.buf))[None].to(self.device)
        # 畳み込みの TF32 の丸めの誤差をモデルが大きくする（区切り方で結果が変わる）ので、ここだけ切る
        with torch.no_grad(), torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            lat = self.net.encode_latent(x).float()
            q, codes, _ = self.net.rvq(lat, n_q or self.n_q)
            rec = self.net.decode_latent(q)[0, -2:].float().cpu().numpy()
        return {"codes": codes[0, -1].cpu().numpy().tolist(), "rec": rec}
