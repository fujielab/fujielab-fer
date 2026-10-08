"""対話（マルチモーダルの VAP など）向けの顔の特徴: 動画 → 25 Hz の (1) → 12.5 Hz のトークン（と、その復号）。

    from fujielab_fer import FaceExpressionRecognizer
    from fujielab_fer.dialogue import FaceTokenizer, extract_video

    fer = FaceExpressionRecognizer(weights="fujielab/fujielab-fer-nano")
    tr = extract_video("talk.mp4", fer, model="n")       # 25 Hz: tr.z [T,86]（正規化した値）・tr.valid [T]・tr.t [T]
    tok = FaceTokenizer.load("<run の dir> または <owner>/<name>")
    enc = tok.encode(tr.z, tr.valid)                     # enc.codes [T/2, n_q]（12.5 Hz）・enc.latent [T/2, 128]・enc.z
    rec = tok.decode(enc.codes)                          # [T, 86]（tok の入力と同じ空間: 基準を引いた正規化した値）

- (1) の特徴（``tr.z``）は、表情・VA・AU・ブレンドシェイプ・頭の向き・視線の 86 次元を、大量の対話の動画の平均・標準偏差で
  正規化したもの（``features.py``）。個人性（その人の普段の顔）を多く含むので、そのまま使うなら注意する。
- トークナイザ（``FaceTokenizer``、(4b) の codec）は、因果的な基準の引き算（``RunningBaseline``、学習と同じ時定数）を
  掛けてから符号化する。学習に使っていない話者で、話者を当てる正解率が偶然に近くなるように学習してある。
- 実時間（カメラ）では ``stream.FaceFeatureStream`` と ``tok.stream()``（``stream.CodecStream``）を使う。結果は同じ。

``FaceTokenizer.load`` に渡せるもの: facefeat/train_seq.py の run の dir か ``last.pt``、``export`` が書いた dir
（``model.safetensors``）、Hugging Face のリポジトリ ``<owner>/<name>[@<revision>]``（``model.safetensors`` を取得）。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import Normalizer, RunningBaseline
from .stream import FaceFeatureStream

MODEL_FILE = "model.safetensors"


# ============================================================ 動画 → 25 Hz の (1)
@dataclass
class FaceTrack:
    """1 人の顔の 25 Hz の系列。``z`` は正規化した (1)（基準は引いていない）、顔が無いフレームは 0。"""

    t: np.ndarray          # [T] 秒（動画の先頭から）
    z: np.ndarray          # [T, D]
    valid: np.ndarray      # [T] bool
    names: list[str]
    model: str             # 正規化の係数の土台のモデル（t / n）

    def save(self, path):
        np.savez_compressed(path, t=self.t, z=self.z, valid=self.valid, names=np.array(self.names), model=self.model)


def video_sar(path) -> float:
    """画素の縦横比（ffprobe が無い・読めないときは 1）。Seamless の一部のように、画素が正方形でない動画がある。"""
    if not shutil.which("ffprobe"):
        return 1.0
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=sample_aspect_ratio", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True, timeout=30, check=False)
        a, _, b = r.stdout.strip().partition(":")
        return float(a) / float(b) if a and b and float(b) > 0 and float(a) > 0 else 1.0
    except (OSError, ValueError, subprocess.SubprocessError):
        return 1.0


def largest_face(faces):
    """既定の顔の選び方: 一番大きい顔。"""
    return max(faces, key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1])) if faces else None


def extract_video(path, fer, model: str = "t", select=largest_face, start: float = 0.0, duration: float | None = None,
                  crop=None, rate: float = 25.0, progress: bool = False) -> FaceTrack:
    """動画 → 1 人の顔の 25 Hz の (1)。

    fer: ``FaceExpressionRecognizer``（``model`` と同じ土台の重み: t = py-feat v28、n = ``fujielab/fujielab-fer-nano``）。
    select: 顔のリスト → 使う顔（None なら顔なし）。既定は一番大きい顔。2 人が並ぶ動画では ``crop`` で片側を切り出す。
    crop: (x0, y0, x1, y1)（0〜1 の割合）。画素の縦横比を直した後のフレームから切り出す。
    フレームの時刻は動画の時刻（``CAP_PROP_POS_MSEC``）。25 Hz への合わせ方は ``FaceFeatureStream`` と同じ。
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"開けない: {path}")
    sar = video_sar(path)
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    fs = FaceFeatureStream(model=model, rate=rate)
    ts, zs, vs = [], [], []
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if duration is not None and t > start + duration:
                break
            if abs(sar - 1.0) > 1e-3:
                h, w = frame.shape[:2]
                frame = cv2.resize(frame, (round(w * sar), h), interpolation=cv2.INTER_AREA)
            if crop is not None:
                h, w = frame.shape[:2]
                x0, y0, x1, y1 = crop
                frame = np.ascontiguousarray(frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)])
            for fr in fs.push(t, select(fer(frame))):
                ts.append(fr.t)
                zs.append(fr.z_norm)
                vs.append(fr.valid)
            i += 1
            if progress and i % 500 == 0:
                print(f"\r{i}/{n_total} フレーム", end="", flush=True)
    finally:
        cap.release()
    if progress:
        print()
    D = len(fs.names)
    return FaceTrack(np.asarray(ts, np.float64), np.asarray(zs, np.float32).reshape(-1, D), np.asarray(vs, bool),
                     list(fs.names), model)


# ============================================================ (4b) トークナイザ
@dataclass
class Encoded:
    codes: np.ndarray      # [T/2, n_q] int（12.5 Hz、トークン k はフレーム 2k・2k+1 に当たり、2k+1 までを見て決まる）
    latent: np.ndarray     # [T/2, latent] 量子化した潜在（使ったコードブックの和）
    z: np.ndarray          # [T, D] モデルの入力（基準を引いた値、顔なしは 0）
    valid: np.ndarray      # [T]


class FaceTokenizer:
    """(4b) Mimi 型の顔のトークナイザ（``seqmodels.FaceCodec``）。25 Hz の (1) → 12.5 Hz の RVQ のトークン → 復号。"""

    def __init__(self, net, config: dict, device: str = "cpu"):
        import torch

        self.torch = torch
        self.net = net.to(device).eval()
        self.config, self.device = config, device
        self.model = config["model"]
        self.baseline_tau = config.get("baseline_tau")
        self.n_q, self.K = config["n_q"], config["K"]
        self.names = list(config["names"])

    # ---------------------------------------------------------------- 読み込み・書き出し
    @classmethod
    def load(cls, path: str | os.PathLike, device: str | None = None) -> FaceTokenizer:
        import torch

        from .seqmodels import FaceCodec

        sd, config = _load_codec(path)
        D = len(config["names"])
        net = FaceCodec(D + 1, D, n_q=config["n_q"], K=config["K"])
        net.load_state_dict(sd)
        if "norm_mean" in config:
            nz = Normalizer.default(config["model"])
            if not (np.allclose(nz.mean, config["norm_mean"], atol=1e-4) and np.allclose(nz.std, config["norm_std"], atol=1e-4)):
                warnings.warn(f"{path}: 学習に使った正規化の係数（{config.get('norm_created')}）と、同梱の係数"
                              f"（{nz.stats.get('created')}）が違う。fujielab-fer の版を合わせること", stacklevel=2)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return cls(net, config, device)

    def export(self, out_dir: str | os.PathLike, **extra):
        """``model.safetensors``（config は metadata にも）と ``config.json`` を書く（HF に置く形）。"""
        from safetensors.torch import save_file

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        cfg = {k: v for k, v in {**self.config, **extra}.items() if k != "path"}     # path は読むときに付ける
        if "norm_mean" not in cfg:                     # 学習に使った正規化の係数（同梱のものと違えば読むときに警告）
            nz = Normalizer.default(self.model)
            cfg.update(norm_mean=nz.mean.tolist(), norm_std=nz.std.tolist(), norm_created=nz.stats.get("created"))
        sd = {k: v.detach().cpu().contiguous() for k, v in self.net.state_dict().items()}
        save_file(sd, str(out / MODEL_FILE), metadata={"config": json.dumps(cfg, ensure_ascii=False)})
        (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1))
        return out

    # ---------------------------------------------------------------- 系列をまとめて
    def prepare(self, z: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """正規化した (1) [T, D] → モデルの入力（学習と同じ基準の引き算、顔なしは 0）。"""
        z = np.asarray(z, np.float32).copy()
        v = np.asarray(valid, bool)
        z[~v] = 0.0
        if self.baseline_tau:
            z = RunningBaseline(z.shape[1], tau=self.baseline_tau).apply(z, v)
            z[~v] = 0.0
        return z

    def encode(self, z: np.ndarray, valid: np.ndarray, n_q: int | None = None) -> Encoded:
        """正規化した (1) [T, D]（25 Hz、基準は引かない）→ トークン。T が奇数なら最後のフレームは捨てる。"""
        torch = self.torch
        v = np.asarray(valid, bool)
        x = self.prepare(z, v)
        T = len(x) - len(x) % 2
        x, v = x[:T], v[:T]
        inp = torch.from_numpy(np.concatenate([x, v[:, None].astype(np.float32)], -1))[None].to(self.device)
        n_q = n_q or self.n_q

        def fn(u):
            q, codes, _ = self.net.rvq(self.net.encode_latent(u).float(), n_q)
            return torch.cat([q, codes.float()], -1)

        with torch.no_grad(), torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            y = chunked(fn, inp)[0].cpu().numpy()
        lat = y[:, :-n_q].astype(np.float32)
        return Encoded(y[:, -n_q:].round().astype(np.int64), lat, x, v)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """トークン [T/2, n_q]（n_q は少なくてもよい）→ 復元 [T, D]（モデルの入力と同じ空間）。"""
        torch = self.torch
        c = torch.as_tensor(np.asarray(codes), dtype=torch.long, device=self.device)[None]
        with torch.no_grad(), torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            q = self.net.rvq.decode(c)
            rec = chunked(lambda u: self.net.decode_latent(u), q, ratio=2.0, chunk=2000, ctx=750)[0]
        return rec.float().cpu().numpy()

    def stream(self, context: int = 512):
        """実時間用（``stream.CodecStream``）。``FaceFeatureStream(model=tok.model, baseline_tau=tok.baseline_tau)``
        の ``z``（基準を引いた値）を 1 フレームずつ渡す。"""
        from .stream import CodecStream

        info = {"model": self.model, "baseline_tau": self.baseline_tau, "n_q": self.n_q, "K": self.K,
                "names": self.names, **{k: self.config.get(k) for k in ("path", "step", "adv", "name")}}
        return CodecStream(self.net, info, self.device, context)


def chunked(fn, inp, chunk: int = 4000, ctx: int = 1500, ratio: float = 0.5):
    """長い入力 [1,T,D] を、前に ``ctx`` の文脈を付けた区切りで因果的なモデルに通す（注意の窓 × 層の数 < 文脈なので、
    全体を一度に通したのと同じ）。``ratio``: 入力の 1 つあたりの出力の数（符号化 0.5、復号 2）。"""
    import torch

    T = inp.shape[1]
    if T <= chunk + ctx:
        return fn(inp)
    outs = []
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        lo = max(0, s - ctx)
        y = fn(inp[:, lo:e])
        outs.append(y[:, int((s - lo) * ratio):int((e - lo) * ratio)])
    return torch.cat(outs, 1)


def _load_codec(path) -> tuple[dict, dict]:
    """→ (state_dict, config)。"""
    import torch

    p = Path(path)
    if not p.exists():
        repo, _, rev = str(path).partition("@")
        if repo.count("/") != 1 or repo.startswith((".", "/")):
            raise FileNotFoundError(path)
        from huggingface_hub import hf_hub_download

        p = Path(hf_hub_download(repo, MODEL_FILE, revision=rev or None))
    if p.is_dir():
        p = p / MODEL_FILE if (p / MODEL_FILE).exists() else p / "last.pt"
    if p.suffix == ".safetensors":
        from safetensors import safe_open
        from safetensors.torch import load_file

        with safe_open(str(p), "pt") as f:
            config = json.loads(f.metadata()["config"])
        return load_file(str(p)), {**config, "path": str(p)}
    c = torch.load(p, map_location="cpu", weights_only=False)        # train_seq.py の last.pt
    a = c["args"]
    if a.get("arch") != "codec":
        raise ValueError(f"{p}: codec ではない（{a.get('arch')}）")
    tag = a.get("data") or f"paraling_{a['model']}"
    config = {"arch": "codec", "model": a["model"], "baseline_tau": float(tag.split("_rb")[1]) if "_rb" in tag else None,
              "n_q": a["n_q"], "K": a["K"], "names": [str(n) for n in c["names"]], "rate": 25.0, "token_rate": 12.5,
              "step": c.get("step"), "adv": a.get("adv"), "data": tag, "name": p.parent.name, "path": str(p)}
    return c["net"], config


def main(argv=None):
    """動画 → npz（25 Hz の (1)、任意でトークン）。

        fujielab-fer-dialogue talk.mp4 -o talk.npz --model n --codec <run の dir または HF のリポジトリ>
        fujielab-fer-dialogue side_by_side.mp4 -o right.npz --crop 0.5,0,1,1      # 右半分の人
    """
    import argparse

    ap = argparse.ArgumentParser(description="動画 → 対話向けの顔の特徴（25 Hz の (1)・12.5 Hz のトークン）")
    ap.add_argument("video")
    ap.add_argument("-o", "--out", required=True, help="出力の npz")
    ap.add_argument("--model", default="n", choices=["t", "n"], help="土台のモデル（t = py-feat v28、n = nano）")
    ap.add_argument("--weights", default=None, help="表情のモデルの重み（省略時は --model に合わせる）")
    ap.add_argument("--codec", default=None, help="トークナイザ（run の dir・model.safetensors の dir・HF のリポジトリ）")
    ap.add_argument("--n-q", type=int, default=None, help="使うコードブックの数（省略時はすべて）")
    ap.add_argument("--crop", default=None, help="x0,y0,x1,y1（0〜1）。2 人が並ぶ動画で片側を使うときなど")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)

    from . import FaceExpressionRecognizer

    weights = a.weights or ("fujielab/fujielab-fer-nano" if a.model == "n" else None)
    fer = FaceExpressionRecognizer(weights=weights, device=a.device)
    crop = tuple(float(c) for c in a.crop.split(",")) if a.crop else None
    tr = extract_video(a.video, fer, model=a.model, start=a.start, duration=a.duration, crop=crop, progress=True)
    out = {"t": tr.t, "z": tr.z, "valid": tr.valid, "names": np.array(tr.names), "model": tr.model}
    if a.codec:
        tok = FaceTokenizer.load(a.codec, a.device)
        if tok.model != a.model:
            raise SystemExit(f"トークナイザの土台（{tok.model}）と --model（{a.model}）が違う")
        enc = tok.encode(tr.z, tr.valid, a.n_q)
        out.update(codes=enc.codes, latent=enc.latent, z_in=enc.z, codec=str(a.codec))
    np.savez_compressed(a.out, **out)
    print(f"{a.out}: {len(tr.z)} フレーム（顔あり {tr.valid.mean():.0%}）" + (f"、トークン {out['codes'].shape}" if a.codec else ""))


if __name__ == "__main__":
    main()
