"""Face features for dialogue (multimodal VAP etc.): video -> (1) at 25 Hz -> tokens at 12.5 Hz (and their decoding).

    from fujielab_fer import FaceExpressionRecognizer
    from fujielab_fer.dialogue import FaceTokenizer, extract_video

    fer = FaceExpressionRecognizer(weights="fujielab/fujielab-fer-nano")
    tr = extract_video("talk.mp4", fer, model="n")       # 25 Hz: tr.z [T,86] (normalized values), tr.valid [T], tr.t [T]
    tok = FaceTokenizer.load("<run dir> or <owner>/<name>")
    enc = tok.encode(tr.z, tr.valid)                     # enc.codes [T/2, n_q] (12.5 Hz), enc.latent [T/2, 128], enc.z
    rec = tok.decode(enc.codes)                          # [T, 86] (same space as tok's input: baseline-subtracted normalized values)

- The (1) features (``tr.z``) are 86 dims of expression, VA, AUs, blendshapes, head orientation and gaze, normalized
  with the mean and std over a large set of dialogue videos (``features.py``). They contain a lot of identity
  information (the person's usual face), so take care when using them as is.
- The tokenizer (``FaceTokenizer``, the (4b) codec) applies causal baseline subtraction (``RunningBaseline``, same
  time constant as in training) before encoding. It is trained so that speaker-identification accuracy on speakers
  not seen in training is close to chance.
- In real time (camera), use ``stream.FaceFeatureStream`` and ``tok.stream()`` (``stream.CodecStream``). Same results.

``FaceTokenizer.load`` accepts: a facefeat/train_seq.py run dir or ``last.pt``, a dir written by ``export``
(``model.safetensors``), or a Hugging Face repository ``<owner>/<name>[@<revision>]`` (downloads ``model.safetensors``).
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


# ============================================================ video -> (1) at 25 Hz
@dataclass
class FaceTrack:
    """25 Hz sequence of one person's face. ``z`` is the normalized (1) (no baseline subtraction); 0 for frames without a face."""

    t: np.ndarray          # [T] seconds (from the start of the video)
    z: np.ndarray          # [T, D]
    valid: np.ndarray      # [T] bool
    names: list[str]
    model: str             # base model of the normalization coefficients (t / n)

    def save(self, path):
        np.savez_compressed(path, t=self.t, z=self.z, valid=self.valid, names=np.array(self.names), model=self.model)


def video_sar(path) -> float:
    """Pixel aspect ratio (1 if ffprobe is missing or fails). Some videos, such as part of Seamless, have non-square pixels."""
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
    """Default face selection: the largest face."""
    return max(faces, key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1])) if faces else None


def extract_video(path, fer, model: str = "t", select=largest_face, start: float = 0.0, duration: float | None = None,
                  crop=None, rate: float = 25.0, progress: bool = False) -> FaceTrack:
    """Video -> (1) at 25 Hz for one person's face.

    fer: ``FaceExpressionRecognizer`` (with the same base weights as ``model``: t = py-feat v28, n = ``fujielab/fujielab-fer-nano``).
    select: list of faces -> the face to use (None = no face). Default: the largest face. For side-by-side videos of two people, crop one side with ``crop``.
    crop: (x0, y0, x1, y1) (fractions 0-1). Cropped from the frame after pixel aspect ratio correction.
    Frame times are the video timestamps (``CAP_PROP_POS_MSEC``). Alignment to 25 Hz is the same as ``FaceFeatureStream``.
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open: {path}")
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
                print(f"\r{i}/{n_total} frames", end="", flush=True)
    finally:
        cap.release()
    if progress:
        print()
    D = len(fs.names)
    return FaceTrack(np.asarray(ts, np.float64), np.asarray(zs, np.float32).reshape(-1, D), np.asarray(vs, bool),
                     list(fs.names), model)


# ============================================================ (4b) tokenizer
@dataclass
class Encoded:
    codes: np.ndarray      # [T/2, n_q] int (12.5 Hz; token k covers frames 2k and 2k+1 and is determined from frames up to 2k+1)
    latent: np.ndarray     # [T/2, latent] quantized latent (sum over the codebooks used)
    z: np.ndarray          # [T, D] model input (baseline-subtracted values, 0 when no face)
    valid: np.ndarray      # [T]


class FaceTokenizer:
    """(4b) Mimi-style face tokenizer (``seqmodels.FaceCodec``). (1) at 25 Hz -> RVQ tokens at 12.5 Hz -> decoding."""

    def __init__(self, net, config: dict, device: str = "cpu"):
        import torch

        self.torch = torch
        self.net = net.to(device).eval()
        self.config, self.device = config, device
        self.model = config["model"]
        self.baseline_tau = config.get("baseline_tau")
        self.n_q, self.K = config["n_q"], config["K"]
        self.names = list(config["names"])

    # ---------------------------------------------------------------- loading / exporting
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
                warnings.warn(f"{path}: the normalization coefficients used in training ({config.get('norm_created')}) differ "
                              f"from the bundled ones ({nz.stats.get('created')}). Use a matching fujielab-fer version",
                              stacklevel=2)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return cls(net, config, device)

    def export(self, out_dir: str | os.PathLike, **extra):
        """Write ``model.safetensors`` (config also in its metadata) and ``config.json`` (layout for HF)."""
        from safetensors.torch import save_file

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        cfg = {k: v for k, v in {**self.config, **extra}.items() if k != "path"}     # path is added when loading
        if "norm_mean" not in cfg:                     # normalization coefficients used in training (warns on load if they differ from the bundled ones)
            nz = Normalizer.default(self.model)
            cfg.update(norm_mean=nz.mean.tolist(), norm_std=nz.std.tolist(), norm_created=nz.stats.get("created"))
        sd = {k: v.detach().cpu().contiguous() for k, v in self.net.state_dict().items()}
        save_file(sd, str(out / MODEL_FILE), metadata={"config": json.dumps(cfg, ensure_ascii=False)})
        (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1))
        return out

    # ---------------------------------------------------------------- whole sequences
    def prepare(self, z: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """Normalized (1) [T, D] -> model input (same baseline subtraction as training, 0 when no face)."""
        z = np.asarray(z, np.float32).copy()
        v = np.asarray(valid, bool)
        z[~v] = 0.0
        if self.baseline_tau:
            z = RunningBaseline(z.shape[1], tau=self.baseline_tau).apply(z, v)
            z[~v] = 0.0
        return z

    def encode(self, z: np.ndarray, valid: np.ndarray, n_q: int | None = None) -> Encoded:
        """Normalized (1) [T, D] (25 Hz, no baseline subtraction) -> tokens. If T is odd, the last frame is dropped."""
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
        """Tokens [T/2, n_q] (n_q may be smaller) -> reconstruction [T, D] (same space as the model input)."""
        torch = self.torch
        c = torch.as_tensor(np.asarray(codes), dtype=torch.long, device=self.device)[None]
        with torch.no_grad(), torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            q = self.net.rvq.decode(c)
            rec = chunked(lambda u: self.net.decode_latent(u), q, ratio=2.0, chunk=2000, ctx=750)[0]
        return rec.float().cpu().numpy()

    def stream(self, context: int = 512):
        """For real time (``stream.CodecStream``). Feed the ``z`` (baseline-subtracted values) of
        ``FaceFeatureStream(model=tok.model, baseline_tau=tok.baseline_tau)`` one frame at a time."""
        from .stream import CodecStream

        info = {"model": self.model, "baseline_tau": self.baseline_tau, "n_q": self.n_q, "K": self.K,
                "names": self.names, **{k: self.config.get(k) for k in ("path", "step", "adv", "name")}}
        return CodecStream(self.net, info, self.device, context)


def chunked(fn, inp, chunk: int = 4000, ctx: int = 1500, ratio: float = 0.5):
    """Run a long input [1,T,D] through the causal model in chunks, each prefixed with ``ctx`` frames of context
    (attention window x number of layers < context, so this equals running it all at once). ``ratio``: outputs per
    input step (0.5 for encoding, 2 for decoding)."""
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
    """-> (state_dict, config)."""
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
    c = torch.load(p, map_location="cpu", weights_only=False)        # last.pt from train_seq.py
    a = c["args"]
    if a.get("arch") != "codec":
        raise ValueError(f"{p}: not a codec ({a.get('arch')})")
    tag = a.get("data") or f"paraling_{a['model']}"
    config = {"arch": "codec", "model": a["model"], "baseline_tau": float(tag.split("_rb")[1]) if "_rb" in tag else None,
              "n_q": a["n_q"], "K": a["K"], "names": [str(n) for n in c["names"]], "rate": 25.0, "token_rate": 12.5,
              "step": c.get("step"), "adv": a.get("adv"), "data": tag, "name": p.parent.name, "path": str(p)}
    return c["net"], config


def main(argv=None):
    """Video -> npz ((1) at 25 Hz, optionally tokens).

        fujielab-fer-dialogue talk.mp4 -o talk.npz --model n --codec <run dir or HF repository>
        fujielab-fer-dialogue side_by_side.mp4 -o right.npz --crop 0.5,0,1,1      # person on the right half
    """
    import argparse

    ap = argparse.ArgumentParser(description="video -> face features for dialogue ((1) at 25 Hz, tokens at 12.5 Hz)")
    ap.add_argument("video")
    ap.add_argument("-o", "--out", required=True, help="output npz")
    ap.add_argument("--model", default="n", choices=["t", "n"], help="base model (t = py-feat v28, n = nano)")
    ap.add_argument("--weights", default=None, help="expression model weights (default: according to --model)")
    ap.add_argument("--codec", default=None, help="tokenizer (run dir, dir with model.safetensors, or HF repository)")
    ap.add_argument("--n-q", type=int, default=None, help="number of codebooks to use (default: all)")
    ap.add_argument("--crop", default=None, help="x0,y0,x1,y1 (0-1), e.g. to use one side of a side-by-side video of two people")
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
            raise SystemExit(f"tokenizer base model ({tok.model}) differs from --model ({a.model})")
        enc = tok.encode(tr.z, tr.valid, a.n_q)
        out.update(codes=enc.codes, latent=enc.latent, z_in=enc.z, codec=str(a.codec))
    np.savez_compressed(a.out, **out)
    print(f"{a.out}: {len(tr.z)} frames (face present {tr.valid.mean():.0%})" + (f", tokens {out['codes'].shape}" if a.codec else ""))


if __name__ == "__main__":
    main()
