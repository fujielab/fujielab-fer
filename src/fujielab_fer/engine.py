"""Fast inference engine: face chips (256x256) -> all py-feat v28 outputs.

What makes it fast (differences from py-feat's ``MultitaskModel``):

1. **CUDA Graph**: everything from preprocessing (BGR->RGB, /255, antialiased resize to 224, ImageNet normalization)
   to packing all model outputs is one graph per batch size. B=1 inference consists of about 700 kernel launches,
   and the CPU launch overhead exceeds the GPU compute (about 7 ms), especially when the CPU is busy. With a graph
   there is a single launch.
2. **Input is uint8 chips only**: send only the 256x256x3 uint8 chips cropped on the CPU (196 KB), not whole frames.
3. **One output transfer**: pack all outputs into a single float32 tensor before moving to the CPU (py-feat does 11).
4. **No syncs**: Python list indexing inside the model (a sync every call) is replaced by buffers (``_pyfeat_v2``).

Numerically identical to py-feat (bf16 autocast, py-feat's CUDA default). Checked by ``tests/test_equivalence.py``.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ._pyfeat_v2 import AU_NAMES, BLENDSHAPE_NAMES, DLIB68_FROM_MP478, EMOTION_NAMES, N_MESH, MultitaskV28

CHIP_SIZE = 256
MODEL_INPUT = 224
EXPAND_BBOX = 1.2
HF_REPO = "py-feat/face_multitask_v2"
HF_FILE = "face_multitask_v28.safetensors"
HF_REVISION = "66c65f28f15394347db9333833250b73a052486d"
STUDENT_FILE = "model.safetensors"   # weight file name inside the HF repository of a distilled student
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# column layout of the packed output
_N_AU, _N_EMO, _N_BS = len(AU_NAMES), len(EMOTION_NAMES), len(BLENDSHAPE_NAMES)
_LAYOUT = [("au", _N_AU), ("emotion", _N_EMO), ("va", 2), ("pose", 6), ("gaze", 2), ("blendshapes", _N_BS),
           ("mesh", N_MESH * 3)]
_SLICES, _o = {}, 0
for _k, _n in _LAYOUT:
    _SLICES[_k] = slice(_o, _o + _n)
    _o += _n
OUT_DIM = _o


def resolve_weights(path: str | None = None) -> str:
    """Path to the weights. Given path -> env var ``FUJIELAB_FER_WEIGHTS`` -> download py-feat v28 from HF (pinned revision).

    If the given path does not exist locally and has the form ``<owner>/<name>`` (``@<revision>`` allowed), it is
    treated as a Hugging Face repository and ``model.safetensors`` is downloaded (e.g. the distilled student
    ``fujielab/fujielab-fer-nano``; for a private repo, run ``hf auth login`` first).
    """
    path = path or os.environ.get("FUJIELAB_FER_WEIGHTS")
    from huggingface_hub import hf_hub_download

    if not path:
        return hf_hub_download(HF_REPO, HF_FILE, revision=HF_REVISION)
    if os.path.exists(path):
        return path
    repo, _, rev = path.partition("@")
    if repo.count("/") == 1 and not repo.startswith((".", "/")):
        return hf_hub_download(repo, STUDENT_FILE, revision=rev or None)
    raise FileNotFoundError(path)


def load_model(path: str) -> MultitaskV28:
    """safetensors -> ``MultitaskV28`` (AFG fused). Reads both the released py-feat weights (teacher) and distilled
    students (written by distill/train.py; backbone name in the metadata config, AFG already in fused form)."""
    import json

    from safetensors import safe_open
    from safetensors.torch import load_file

    sd = load_file(path, device="cpu")
    if any(k.startswith("afg.heads.") for k in sd):          # released py-feat weights
        model = MultitaskV28()
        model.load_pyfeat_state_dict(sd)
        model.afg.fuse()
        return model
    with safe_open(path, framework="pt", device="cpu") as f:
        cfg = json.loads((f.metadata() or {}).get("config", "{}"))
    model = MultitaskV28({k: cfg[k] for k in ("backbone", "afg_channels", "image_size") if k in cfg})
    model.afg.fuse()
    model.load_state_dict(sd, strict=True)
    return model


@dataclass
class RawOutput:
    """Outputs for N faces (numpy). Coordinates are 0-1 on the chip (``mesh``)."""

    au: np.ndarray            # [N,20] occurrence probabilities
    emotion: np.ndarray       # [N,7] softmax
    va: np.ndarray            # [N,2] valence, arousal (-1 to 1)
    pose: np.ndarray          # [N,6] raw model values (rvec 3 + tvec 3, camera coordinates with y pointing down)
    gaze: np.ndarray          # [N,2] raw model values (yaw, pitch; rad, pitch positive downward)
    blendshapes: np.ndarray   # [N,52]
    mesh: np.ndarray          # [N,478,3] 0-1 on the chip (z is a depth ordering, unitless)

    @staticmethod
    def from_packed(a: np.ndarray) -> RawOutput:
        d = {k: a[:, s] for k, s in _SLICES.items()}
        d["mesh"] = d["mesh"].reshape(-1, N_MESH, 3)
        return RawOutput(**d)


class MultitaskEngine:
    """uint8 BGR chips ``[N,256,256,3]`` -> :class:`RawOutput`.

    Args:
        weights: path to the safetensors (downloaded from HF if omitted)
        device: "cuda", "cuda:1", "cpu", etc.
        amp: autocast (default True on CUDA = same as py-feat's default)
        amp_dtype: "bf16" (same as training, default) or "fp16"
        model: a ``MultitaskV28`` with weights already loaded (instead of ``weights``; AFG must already be fuse()d)
        cuda_graph: use CUDA Graph (default True on CUDA)
        max_batch: max number of faces per run (graphs are built for sizes 1,2,4,...,max_batch; the rest is zero-padded)
        with_gaze / with_blendshapes: whether to run the gaze / blendshape heads (False is slightly faster; outputs NaN)
        channels_last: run convolutions in NHWC (faster on CUDA; same numbers)
        compile: fuse ops with ``torch.compile`` (inductor). True or a mode name. Takes tens of seconds on first run
    """

    def __init__(self, weights: str | None = None, device: str = "cuda", amp: bool | None = None,
                 cuda_graph: bool | None = None, max_batch: int = 8, with_gaze: bool = True,
                 with_blendshapes: bool = True, channels_last: bool = True, compile: bool | str = False,
                 amp_dtype: str = "bf16", model: torch.nn.Module | None = None):

        self.device = torch.device(device)
        is_cuda = self.device.type == "cuda"
        self.amp = is_cuda if amp is None else amp
        self.amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[amp_dtype]
        self.use_graph = is_cuda if cuda_graph is None else cuda_graph
        self.with_gaze, self.with_blendshapes = with_gaze, with_blendshapes
        self.max_batch = max_batch
        self.buckets = [b for b in (1, 2, 4, 8, 16, 32, 64) if b < max_batch] + [max_batch]

        if model is None:
            model = load_model(resolve_weights(weights))
        self.model = model.to(self.device).eval()
        self.channels_last = channels_last and is_cuda
        if self.channels_last:
            self.model = self.model.to(memory_format=torch.channels_last)
        self._net = self.model
        if compile:
            mode = compile if isinstance(compile, str) else "default"
            # CUDA Graph is applied by us, so inductor does not use it
            mode = {"default": None, "max-autotune": "max-autotune-no-cudagraphs"}.get(mode, mode)
            self._net = torch.compile(self.model, mode=mode, dynamic=False)
        self._mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1) * 255.0
        self._std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1) * 255.0
        self._graphs: dict[int, tuple] = {}
        self._lock = threading.Lock()
        if is_cuda:
            torch.backends.cudnn.benchmark = True

    # ------------------------------------------------------------------ core
    def _forward_packed(self, chips_u8: torch.Tensor) -> torch.Tensor:
        """chips_u8: [B,256,256,3] uint8 BGR (GPU) -> [B, OUT_DIM] float32."""
        x = chips_u8.permute(0, 3, 1, 2).flip(1).float()                  # BGR->RGB, [B,3,256,256], 0-255
        # py-feat: /255 -> antialiased resize to 224 -> ImageNet normalization (resize is linear, so /255 is folded into the normalization)
        size = self.model.cfg.get("image_size", MODEL_INPUT)   # students may be smaller than 224
        x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
        x = (x - self._mean) / self._std
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp):
            o = self._net(x, with_gaze=self.with_gaze, with_blendshapes=self.with_blendshapes)
        B = x.shape[0]
        nan = lambda n: torch.full((B, n), float("nan"), device=x.device)
        parts = [o["au"].float(), F.softmax(o["emotion_logits"].float(), dim=-1), o["va"].float(), o["pose"].float(),
                 o["gaze"].float() if self.with_gaze else nan(2),
                 o["blendshapes"].float() if self.with_blendshapes else nan(_N_BS),
                 o["mesh"].float().reshape(B, -1)]
        return torch.cat(parts, dim=1)

    def _graph_for(self, B: int):
        g = self._graphs.get(B)
        if g is not None:
            return g
        static_in = torch.zeros((B, CHIP_SIZE, CHIP_SIZE, 3), dtype=torch.uint8, device=self.device)
        s = torch.cuda.Stream(self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3):                                            # cudnn algorithm selection and memory allocation outside the graph
                self._forward_packed(static_in)
        torch.cuda.current_stream(self.device).wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph):
            static_out = self._forward_packed(static_in)
        g = (graph, static_in, static_out)
        self._graphs[B] = g
        return g

    def warmup(self, sizes: list[int] | None = None):
        """Build the graphs ahead of time (avoids the delay on the first call)."""
        for b in sizes or self.buckets:
            self.run(np.zeros((b, CHIP_SIZE, CHIP_SIZE, 3), np.uint8))

    @torch.inference_mode()
    def run_packed(self, chips: np.ndarray) -> np.ndarray:
        """chips: [N,256,256,3] uint8 BGR -> [N, OUT_DIM] float32."""
        N = len(chips)
        if N == 0:
            return np.zeros((0, OUT_DIM), np.float32)
        outs = []
        with self._lock:
            for s in range(0, N, self.max_batch):
                c = chips[s:s + self.max_batch]
                n = len(c)
                src = torch.from_numpy(np.ascontiguousarray(c))
                if not self.use_graph:
                    outs.append(self._forward_packed(src.to(self.device)).cpu().numpy())
                    continue
                B = next(b for b in self.buckets if b >= n)
                graph, static_in, static_out = self._graph_for(B)
                static_in[:n].copy_(src, non_blocking=False)
                if n < B:
                    static_in[n:].zero_()
                graph.replay()
                outs.append(static_out[:n].cpu().numpy())
        return np.concatenate(outs) if len(outs) > 1 else outs[0]

    def run(self, chips: np.ndarray) -> RawOutput:
        return RawOutput.from_packed(self.run_packed(chips))


__all__ = [
    "AU_NAMES",
    "BLENDSHAPE_NAMES",
    "CHIP_SIZE",
    "DLIB68_FROM_MP478",
    "EMOTION_NAMES",
    "EXPAND_BBOX",
    "MultitaskEngine",
    "RawOutput",
    "resolve_weights",
]
