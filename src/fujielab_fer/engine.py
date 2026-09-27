"""顔のチップ（256×256）→ py-feat v28 の全出力、を速く回す推論器。

速くするための工夫（py-feat の ``MultitaskModel`` との違い）:

1. **CUDA Graph**: 前処理（BGR→RGB・/255・224 への antialias 縮小・ImageNet の正規化）からモデルの全出力の
   まとめまでを、バッチの大きさごとに 1 本のグラフにする。B=1 の推論は約 700 回のカーネルの起動からなり、GPU の
   計算（約 7 ms）より CPU からの起動の手間の方が大きい（特に CPU が混んでいるとき）。グラフにすると起動は 1 回。
2. **入力は uint8 のチップだけ**: フレーム全体ではなく、CPU で切り出した 256×256×3 の uint8（196 KB）だけを送る。
3. **出力の転送は 1 回**: 全出力を 1 本の float32 のテンソルにまとめてから CPU へ（py-feat は 11 回）。
4. **同期の除去**: モデルの中の Python の list の添字（毎回の同期の原因）を buffer にした（``_pyfeat_v2``）。

数値は py-feat と同じ（bf16 の autocast、py-feat の CUDA の既定）。``tests/test_equivalence.py`` で照合する。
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
STUDENT_FILE = "model.safetensors"   # 蒸留した生徒の HF のリポジトリの中の重みのファイル名
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# まとめた出力の列の並び
_N_AU, _N_EMO, _N_BS = len(AU_NAMES), len(EMOTION_NAMES), len(BLENDSHAPE_NAMES)
_LAYOUT = [("au", _N_AU), ("emotion", _N_EMO), ("va", 2), ("pose", 6), ("gaze", 2), ("blendshapes", _N_BS),
           ("mesh", N_MESH * 3)]
_SLICES, _o = {}, 0
for _k, _n in _LAYOUT:
    _SLICES[_k] = slice(_o, _o + _n)
    _o += _n
OUT_DIM = _o


def resolve_weights(path: str | None = None) -> str:
    """重みのパス。指定 → 環境変数 ``FUJIELAB_FER_WEIGHTS`` → HF から py-feat v28 を取得（リビジョン固定）。

    指定がローカルに無く ``<owner>/<name>``（``@<revision>`` も可）の形なら、Hugging Face のリポジトリとみなして
    ``model.safetensors`` を取得する（例: 蒸留した生徒 ``fujielab/fujielab-fer-nano``。private なら ``hf auth login`` 済みで）。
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
    """safetensors → ``MultitaskV28``（AFG は fuse 済み）。py-feat の配布の重み（教師）と、蒸留した生徒
    （distill/train.py が書く。metadata の config に backbone の名前、AFG は fuse 済みの形）の両方を読む。"""
    import json

    from safetensors import safe_open
    from safetensors.torch import load_file

    sd = load_file(path, device="cpu")
    if any(k.startswith("afg.heads.") for k in sd):          # py-feat の配布の重み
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
    """N 個の顔の出力（numpy）。座標はチップの上の 0〜1（``mesh``）。"""

    au: np.ndarray            # [N,20] 有無の確率
    emotion: np.ndarray       # [N,7] softmax
    va: np.ndarray            # [N,2] valence・arousal（-1〜1）
    pose: np.ndarray          # [N,6] モデルの生の値（rvec 3 + tvec 3、y 軸下向きのカメラ座標）
    gaze: np.ndarray          # [N,2] モデルの生の値（yaw, pitch; rad、pitch は下向きが正）
    blendshapes: np.ndarray   # [N,52]
    mesh: np.ndarray          # [N,478,3] チップの上の 0〜1（z は奥行きの順位で、単位は無い）

    @staticmethod
    def from_packed(a: np.ndarray) -> RawOutput:
        d = {k: a[:, s] for k, s in _SLICES.items()}
        d["mesh"] = d["mesh"].reshape(-1, N_MESH, 3)
        return RawOutput(**d)


class MultitaskEngine:
    """uint8 の BGR のチップ ``[N,256,256,3]`` → :class:`RawOutput`。

    Args:
        weights: safetensors のパス（省略すると HF から取得）
        device: "cuda"・"cuda:1"・"cpu" など
        amp: autocast（CUDA の既定は True = py-feat の既定と同じ）
        amp_dtype: "bf16"（学習と同じ、既定）または "fp16"
        model: 重みを読み込み済みの ``MultitaskV28``（``weights`` の代わりに。AFG は fuse() 済みであること）
        cuda_graph: CUDA Graph を使う（CUDA の既定は True）
        max_batch: 一度に流す顔の数の上限（グラフは 1,2,4,…,max_batch の大きさで作り、端数は 0 で埋める）
        with_gaze / with_blendshapes: 視線・ブレンドシェイプの頭を回すか（False にすると少し速い。出力は NaN）
        channels_last: 畳み込みを NHWC で（CUDA で速い。数値は同じ）
        compile: ``torch.compile``（inductor）で演算を融合する。True または mode の名前。初回に数十秒かかる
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
            # CUDA Graph は自前で掛けるので inductor 側では使わない
            mode = {"default": None, "max-autotune": "max-autotune-no-cudagraphs"}.get(mode, mode)
            self._net = torch.compile(self.model, mode=mode, dynamic=False)
        self._mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1) * 255.0
        self._std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1) * 255.0
        self._graphs: dict[int, tuple] = {}
        self._lock = threading.Lock()
        if is_cuda:
            torch.backends.cudnn.benchmark = True

    # ------------------------------------------------------------------ 本体
    def _forward_packed(self, chips_u8: torch.Tensor) -> torch.Tensor:
        """chips_u8: [B,256,256,3] uint8 BGR（GPU）→ [B, OUT_DIM] float32。"""
        x = chips_u8.permute(0, 3, 1, 2).flip(1).float()                  # BGR→RGB、[B,3,256,256]、0〜255
        # py-feat: /255 → 224 に antialias の縮小 → ImageNet の正規化（縮小は線形なので /255 を正規化にまとめる）
        size = self.model.cfg.get("image_size", MODEL_INPUT)   # 生徒は 224 より小さいことがある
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
            for _ in range(3):                                            # cudnn の選択・メモリの確保をグラフの外で
                self._forward_packed(static_in)
        torch.cuda.current_stream(self.device).wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph):
            static_out = self._forward_packed(static_in)
        g = (graph, static_in, static_out)
        self._graphs[B] = g
        return g

    def warmup(self, sizes: list[int] | None = None):
        """グラフを先に作る（初回の呼び出しの遅れを避ける）。"""
        for b in sizes or self.buckets:
            self.run(np.zeros((b, CHIP_SIZE, CHIP_SIZE, 3), np.uint8))

    @torch.inference_mode()
    def run_packed(self, chips: np.ndarray) -> np.ndarray:
        """chips: [N,256,256,3] uint8 BGR → [N, OUT_DIM] float32。"""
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
