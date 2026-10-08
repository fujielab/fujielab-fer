"""学習した符号化器（train_seq.py の tdnn・codec、train_proj.py の proj、train_hubert.py の hubert）を、抽出した npz に掛ける（プローブ・評価用）。

    encode_file("<run の dir>", npz) → (z [T, d], valid [T])   25 Hz にそろえる（codec の 12.5 Hz は 2 回ずつ繰り返す）
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "facefeat"))
sys.path.insert(0, str(ROOT / "src"))


# 畳み込みの TF32（cuDNN の既定）の丸めの誤差を、学習したモデルが大きくする（潜在で 0.1 ほど。量子化のコードが変わる）
torch.backends.cudnn.allow_tf32 = False


@lru_cache(maxsize=8)
def load(run: str):
    from models import FaceCodec, TDNNEncoder

    c = torch.load(Path(run) / "last.pt", map_location="cpu", weights_only=False)
    a = c["args"]
    if "targets" in a:                                   # (4a) HuBERT 型（train_hubert.py）
        from models import FaceHubert

        net = FaceHubert(c["in_dim"], a["d"], a["layers"], c["n_units"], a["causal"])
        net.load_state_dict(c["net"])
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        return net.to(dev).eval(), {**a, "arch": "hubert", "model": c["data"].split("_")[1], "data": c["data"]}, c, dev
    D = len(c["names"]) if c.get("names") is not None else 0
    if a.get("arch") == "tdnn":
        net = TDNNEncoder(D + 1)
    elif a.get("arch") == "codec":
        net = FaceCodec(D + 1, D, n_q=a["n_q"], K=a["K"])
    elif a.get("arch") == "proj":
        from train_proj import Projector

        net = Projector(c["in_dim"], c["zdim"])
    else:
        raise ValueError(a)
    net.load_state_dict(c["net"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return net.to(dev).eval(), a, c, dev


@torch.no_grad()
def encode_file(run: str, f, n_q: int | None = None):
    import data
    from fujielab_fer.features import Normalizer

    net, a, c, dev = load(str(run))
    if a["arch"] == "proj":
        from train_proj import proj_input

        x, v = proj_input(f, a["model"], c["feat_mean"], c["feat_std"])
        z = net(torch.from_numpy(x).to(dev)).cpu().numpy()
        return z, v
    x, v = data.load_paraling(f, a["model"])
    z = Normalizer.default(a["model"])(x)
    z[~v] = 0.0
    tag = a.get("data") or ""
    if "_rb" in tag:                               # 基準を引いた版で学習したモデル
        from fujielab_fer.features import RunningBaseline

        z = RunningBaseline(z.shape[1], tau=float(tag.split("_rb")[1])).apply(z, v)
        z[~v] = 0.0
    T = len(z) - len(z) % 2
    inp = torch.from_numpy(np.concatenate([z, v[:, None].astype(np.float32)], -1)[:T])[None].to(dev)
    if a["arch"] == "tdnn":
        e = net(inp)[0].cpu().numpy()
    elif a["arch"] == "hubert":                            # 最終層（n_q に層の番号を渡すとその層）
        bidir = not a["causal"]
        e = chunked(lambda u: net.features(u, n_q).float(), inp, right=bidir)[0]
        e = e.repeat_interleave(2, 0).cpu().numpy()
    else:
        q = chunked(lambda u: net.rvq(net.encode_latent(u).float(), n_q)[0], inp)[0]
        e = q.repeat_interleave(2, 0).cpu().numpy()
    return e, v[:T]


def chunked(fn, inp, chunk: int = 4000, ctx: int = 1500, right: bool = False):
    """長い入力 [1,T,D]（25 Hz、T は偶数）を、前（双方向なら後ろも）に ``ctx`` フレームの文脈を付けた区切りで通す
    （注意の窓が 64 トークン × 層の数 < ctx/2 なので、結果は全体を一度に通したのと同じ）。出力は 12.5 Hz [1,T/2,d]。"""
    T = inp.shape[1]
    if T <= chunk + 2 * ctx:
        return fn(inp)
    outs = []
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        lo, hi = max(0, s - ctx), (min(T, e + ctx) if right else e)
        y = fn(inp[:, lo:hi])
        outs.append(y[:, (s - lo) // 2:(e - lo) // 2])
    return torch.cat(outs, 1)


@torch.no_grad()
def decode_file(run: str, f, n_q: int | None = None):
    """codec: 符号化 → 量子化 → 復号した (1) [T, 86]（モデルの入力と同じ空間: 正規化した値、rb の版は基準を引いた値）と、
    その目標（モデルの入力）と valid。"""
    import data
    from fujielab_fer.features import Normalizer, RunningBaseline

    net, a, c, dev = load(str(run))
    assert a["arch"] == "codec", a["arch"]
    x, v = data.load_paraling(f, a["model"])
    z = Normalizer.default(a["model"])(x)
    z[~v] = 0.0
    tag = a.get("data") or ""
    if "_rb" in tag:
        z = RunningBaseline(z.shape[1], tau=float(tag.split("_rb")[1])).apply(z, v)
        z[~v] = 0.0
    T = len(z) - len(z) % 2
    inp = torch.from_numpy(np.concatenate([z, v[:, None].astype(np.float32)], -1)[:T])[None].to(dev)
    q = chunked(lambda u: net.rvq(net.encode_latent(u).float(), n_q)[0], inp)
    # 復号の側も因果的: 量子化した系列を区切って復号する（前の文脈を付ける）
    rec = []
    Tq, ch, ctx = q.shape[1], 2000, 750
    for s in range(0, Tq, ch):
        lo = max(0, s - ctx)
        y = net.decode_latent(q[:, lo:min(Tq, s + ch)])
        rec.append(y[:, 2 * (s - lo):])
    return torch.cat(rec, 1)[0].float().cpu().numpy(), z[:T], v[:T]
