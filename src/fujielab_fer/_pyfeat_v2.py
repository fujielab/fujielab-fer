"""py-feat Detectorv2 の multitask モデル（face_multitask_v28）の推論用の定義。

py-feat 2.1.3（MIT License, Copyright (c) 2022 Jin Hyun Cheong, Tiankang Xie, Sophie Byrne, Eshin Jolly, Luke Chang;
``feat/multitask/model_v2.py``・``heads_v3.py``・``heads_v26.py``）から、v28 の設定
（``use_head_v3=True``・``drop_mefl=True``・``gaze_eye_roi=True``・``gaze_pose_6d=True``・``gaze_bins=180``・
``n_blendshape=52``・``mesh_normalized=True``）で実際に通る経路だけを取り出したもの。重みのキー名は py-feat と同じ
（``load_state_dict(strict=True)`` で読める）。重み自体（HF ``py-feat/face_multitask_v2``）は research-only。

py-feat の実装からの変更（数値は同じ。bf16 の丸めの差だけ）:

- **AFG**: AU ごとの 20 個の 1×1 conv＋BN＋ReLU を、BN を畳み込んだ 1 個の conv（512→20×512）にまとめる。
  MEFL を使わない v28 では空間の特徴 ``U`` は平均しか使われないので、``v = mean(ReLU(conv(x)))`` だけを計算する。
- **目の ROI**: ``mesh[:, [33, 133], :]`` のような Python の list の添字は、毎回 CPU で添字のテンソルを作って GPU へ
  送る（=同期が起きる、CUDA Graph に載らない）ので、添字を buffer として持つ。
- 学習だけに使う部品（``log_var_*``・dropout・distill の経路）は持たない。
"""

from __future__ import annotations

import timm
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import roi_align

N_MESH = 478
AU_NAMES = ["AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10", "AU11", "AU12",
            "AU14", "AU15", "AU17", "AU20", "AU23", "AU24", "AU25", "AU26", "AU28", "AU43"]
EMOTION_NAMES = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "anger"]   # py-feat: Neutral, Happy, ...
# MediaPipe の 52 ブレンドシェイプ（ARKit）の名前（py-feat の MP_BLENDSHAPE_NAMES と同じ順）
BLENDSHAPE_NAMES = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft",
    "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft",
    "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft",
    "jawOpen", "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight",
    "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft",
    "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
]
# MediaPipe の 478 点 → dlib の 68 点（py-feat の DLIB68_FROM_MP478）
DLIB68_FROM_MP478 = [
    127, 234, 93, 132, 58, 172, 136, 150, 176, 148, 152, 377, 400, 379, 365, 397, 356, 70, 63, 105, 66, 107, 336, 296,
    334, 293, 300, 168, 6, 195, 4, 240, 75, 1, 305, 460, 33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380, 61,
    39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87,
]
LEFT_EYE_CORNERS = (33, 133)
RIGHT_EYE_CORNERS = (362, 263)

# v28 の設定（safetensors の metadata の config のうち、推論に効くもの）
V28_CONFIG = dict(
    backbone="convnextv2_tiny.fcmae_ft_in22k_in1k", image_size=224, n_au=20, n_emotion=7, n_blendshape=52,
    afg_channels=512, knn_k=4, unified_lmk_dim=256, gaze_eye_dim=256, gaze_eye_roi_size=4, gaze_eye_box_frac=0.18,
    gaze_bins=180, gaze_bin_lo_deg=-180.0, gaze_bin_hi_deg=180.0,
)


def _mlp3(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


class AFG(nn.Module):
    """AU ごとの特徴。py-feat の ``AFG`` と同じ重み（heads.N.0 = conv, heads.N.1 = BN）を読み、``fuse()`` で 1 個の conv に。"""

    def __init__(self, ch: int, n_au: int):
        super().__init__()
        self.n_au, self.ch = n_au, ch
        self.heads = nn.ModuleList([nn.Sequential(nn.Conv2d(ch, ch, 1, bias=False), nn.BatchNorm2d(ch), nn.ReLU())
                                    for _ in range(n_au)])
        self.fused = None

    @torch.no_grad()
    def fuse(self):
        ws, bs = [], []
        for h in self.heads:
            conv, bn = h[0], h[1]
            s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            ws.append(conv.weight * s[:, None, None, None])
            bs.append(bn.bias - bn.running_mean * s)
        c = nn.Conv2d(self.ch, self.ch * self.n_au, 1, bias=True).to(ws[0].device, ws[0].dtype)
        c.weight.copy_(torch.cat(ws))
        c.bias.copy_(torch.cat(bs))
        self.fused = c
        self.heads = None

    def forward(self, x):
        if self.fused is None:
            U = torch.stack([h(x) for h in self.heads], dim=1)
            return U.mean(dim=(-2, -1))
        B = x.shape[0]
        return F.relu(self.fused(x)).mean(dim=(-2, -1)).view(B, self.n_au, self.ch)


class FGG(nn.Module):
    def __init__(self, ch: int, k: int, n_au: int):
        super().__init__()
        self.k = k
        self.W = nn.Linear(ch, ch, bias=False)
        self.W_self = nn.Linear(ch, ch, bias=False)
        self.register_buffer("not_eye", 1.0 - torch.eye(n_au)[None], persistent=False)

    def forward(self, v):
        v_norm = F.normalize(v, dim=-1)
        sim = torch.bmm(v_norm, v_norm.transpose(1, 2))
        topk = sim.topk(self.k + 1, dim=-1).indices
        adj = torch.zeros_like(sim).scatter_(2, topk, 1.0) * self.not_eye.to(sim.dtype)
        adj = adj / adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return F.relu(self.W_self(v) + torch.bmm(adj, self.W(v)))


class SCHead(nn.Module):
    def __init__(self, n_au: int, ch: int):
        super().__init__()
        # py-feat と同じ初期化（0 にすると relu の勾配が 0 で学習が進まない。教師から写せない幅の生徒で問題になる）
        self.s = nn.Parameter(torch.randn(n_au, ch) * 0.02)

    def forward(self, h):
        h_norm = F.normalize(F.relu(h), dim=-1)
        s_norm = F.normalize(F.relu(self.s), dim=-1)
        return (h_norm * s_norm.unsqueeze(0)).sum(dim=-1).clamp(0.0, 1.0)


class LandmarkHead(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.mlp = _mlp3(ch, 1024, N_MESH * 3)

    def forward(self, gap):
        return self.mlp(gap).view(-1, N_MESH, 3)


class PoseHead(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.mlp = _mlp3(ch, 256, 6)

    def forward(self, gap):
        return self.mlp(gap)


class _MeshFusion(nn.Module):
    """``cat(LN(GAP), LN(Linear(mesh_xy)))``（py-feat の UnifiedFeatures と BlendshapeHead の前段）。"""

    def __init__(self, in_ch: int, lmk_dim: int = 256):
        super().__init__()
        self.proj_lmk = nn.Linear(N_MESH * 2, lmk_dim)
        self.norm_bb = nn.LayerNorm(in_ch)
        self.norm_lmk = nn.LayerNorm(lmk_dim)

    def fuse(self, gap, mesh):
        # fp16 では proj_lmk の出力が大きいとあふれて LayerNorm が NaN になる（学習の初め）ので、ここは fp32 で
        mesh_xy = mesh[:, :, :2].reshape(mesh.shape[0], N_MESH * 2).float()
        with torch.autocast(mesh.device.type, enabled=False):
            lmk = self.norm_lmk(self.proj_lmk(mesh_xy))
            return torch.cat([self.norm_bb(gap.float()), lmk], dim=-1).to(gap.dtype)


class UnifiedFeatures(_MeshFusion):
    forward = _MeshFusion.fuse


class BlendshapeHead(_MeshFusion):
    def __init__(self, in_ch: int, n_bs: int):
        super().__init__(in_ch)
        self.mlp = nn.Sequential(nn.Linear(in_ch + 256, 512), nn.GELU(), nn.Linear(512, n_bs))

    def forward(self, gap, mesh):
        return torch.sigmoid(self.mlp(self.fuse(gap, mesh)))


class EmotionVAHead(nn.Module):
    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.cls_head = nn.Linear(in_dim, n_classes)
        self.va_head = nn.Linear(in_dim, 2)

    def forward(self, u):
        return self.cls_head(u), torch.tanh(self.va_head(u))


class EyeROIEncoder(nn.Module):
    def __init__(self, in_ch: int, out_dim: int, roi_size: int, box_frac: float, image_size: int, feat_stride: int):
        super().__init__()
        self.roi_size = roi_size
        self.half = 0.5 * box_frac * float(image_size)
        self.image_size = float(image_size)
        self.spatial_scale = 1.0 / feat_stride
        self.enc = nn.Sequential(nn.Conv2d(in_ch, 256, 3, padding=1, bias=False), nn.GroupNorm(8, 256), nn.GELU(),
                                 nn.Conv2d(256, 256, 3, padding=1, bias=False), nn.GroupNorm(8, 256), nn.GELU())
        self.proj = nn.Linear(256 * roi_size * roi_size, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.register_buffer("corner_idx", torch.tensor([LEFT_EYE_CORNERS, RIGHT_EYE_CORNERS]), persistent=False)

    def forward(self, feat, mesh01):
        B = feat.shape[0]
        # 目尻・目頭の中点を中心にした正方形（左右の目を 1 回の roi_align にまとめる。py-feat は左右で 2 回）
        mesh_px = mesh01[:, :, :2].detach() * self.image_size
        c = mesh_px[:, self.corner_idx.view(-1), :].view(B, 2, 2, 2).mean(dim=2)      # [B, 2(目), 2(xy)]
        idx = torch.arange(B, device=feat.device, dtype=c.dtype).view(B, 1, 1).expand(B, 2, 1)
        boxes = torch.cat([idx, c - self.half, c + self.half], dim=-1)                 # [B, 2, 5]
        boxes = boxes.transpose(0, 1).reshape(2 * B, 5)                                  # 左の目 B 個 → 右の目 B 個
        r = roi_align(feat, boxes.to(feat.dtype), output_size=self.roi_size, spatial_scale=self.spatial_scale,
                      aligned=True)
        r = self.norm(self.proj(self.enc(r).flatten(1)))
        return r[:B], r[B:]


def rodrigues(rvec):
    theta = rvec.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = rvec / theta
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    zero = torch.zeros_like(kx)
    K = torch.stack([torch.stack([zero, -kz, ky], -1), torch.stack([kz, zero, -kx], -1),
                     torch.stack([-ky, kx, zero], -1)], dim=-2)
    I_ = torch.eye(3, device=rvec.device, dtype=rvec.dtype).expand_as(K)
    t = theta.unsqueeze(-1)
    return I_ + torch.sin(t) * K + (1.0 - torch.cos(t)) * (K @ K)


class GazeHead(nn.Module):
    """py-feat GazeHeadV26（eye ROI・6D の頭部姿勢・L2CS 型の 180 ビン）の推論の経路。"""

    def __init__(self, in_dim: int, n_bins: int, lo_deg: float, hi_deg: float):
        super().__init__()
        self.n_bins = n_bins
        self.left = nn.Linear(in_dim, 2 * n_bins)
        self.right = nn.Linear(in_dim, 2 * n_bins)
        edges = torch.linspace(lo_deg, hi_deg, n_bins + 1)
        self.register_buffer("bin_centers", torch.deg2rad(0.5 * (edges[:-1] + edges[1:])), persistent=False)

    def forward(self, unified, eye_l, eye_r, pose, return_logits: bool = False):
        R = rodrigues(pose[:, :3].float())
        pose_6d = R[:, :, :2].reshape(pose.shape[0], 6).to(unified.dtype)
        xl = torch.cat([unified, eye_l, pose_6d], dim=-1)
        xr = torch.cat([unified, eye_r, pose_6d], dim=-1)
        logits = (0.5 * (self.left(xl) + self.right(xr))).view(-1, 2, self.n_bins)
        gaze = (logits.softmax(dim=-1) * self.bin_centers.to(logits.dtype)).sum(dim=-1)
        return (gaze, logits) if return_logits else gaze


class MultitaskV28(nn.Module):
    """入力 ``[B,3,224,224]``（ImageNet の正規化済み）→ dict（py-feat の MEGraphAUv2.forward の出力の推論に使う部分）。"""

    def __init__(self, cfg: dict | None = None, pretrained_backbone: bool = False, drop_path_rate: float = 0.0):
        """``cfg`` で ``V28_CONFIG`` を上書きする。``backbone`` を timm の別のモデル（例 ``convnextv2_atto.fcmae_ft_in1k``）
        にすると、同じ頭を持つ軽いモデル（蒸留の生徒）になる。"""
        super().__init__()
        c = dict(V28_CONFIG, **(cfg or {}))
        self.cfg = c
        self.backbone = timm.create_model(c["backbone"], pretrained=pretrained_backbone, features_only=True,
                                          out_indices=[-2, -1], drop_path_rate=drop_path_rate)
        chs, reds = self.backbone.feature_info.channels(), self.backbone.feature_info.reduction()
        in_ch, A = chs[-1], c["afg_channels"]
        self.proj = nn.Conv2d(in_ch, A, 1, bias=False)
        self.afg = AFG(A, c["n_au"])
        self.fgg = FGG(A, c["knn_k"], c["n_au"])
        self.sc = SCHead(c["n_au"], A)
        self.lmk = LandmarkHead(A)
        self.pose = PoseHead(A)
        self.blendshape = BlendshapeHead(A, c["n_blendshape"])
        self.unified = UnifiedFeatures(in_ch, c["unified_lmk_dim"])
        u_dim = in_ch + c["unified_lmk_dim"]
        self.emotion = EmotionVAHead(u_dim, c["n_emotion"])
        self.gaze_eye_enc = EyeROIEncoder(chs[0], c["gaze_eye_dim"], c["gaze_eye_roi_size"], c["gaze_eye_box_frac"],
                                          c["image_size"], reds[0])
        self.gaze = GazeHead(u_dim + c["gaze_eye_dim"] + 6, c["gaze_bins"], c["gaze_bin_lo_deg"],
                             c["gaze_bin_hi_deg"])

    def load_pyfeat_state_dict(self, sd: dict):
        sd = {k: v for k, v in sd.items() if not k.startswith("log_var_")}
        self.load_state_dict(sd, strict=True)

    def forward(self, x, with_gaze: bool = True, with_blendshapes: bool = True, gaze_logits: bool = False,
                return_feats: bool = False):
        """``return_feats=True`` で各頭への入力のベクトルも返す（顔の特徴抽出器の (2) 用）:
        ``feat_c5``（backbone の最後の段の空間平均、表情・VA・視線の頭へ）・``feat_gx``（proj の空間平均、メッシュ・姿勢・
        ブレンドシェイプの頭へ）・``feat_eye``（左右の目の ROI の特徴、視線の頭へ）。"""
        c4, c5 = self.backbone(x)
        X = self.proj(c5)
        gX = X.mean(dim=(-2, -1))
        mesh = self.lmk(gX)                              # [B,478,3]、チップ上で 0〜1
        pose = self.pose(gX)                             # [B,6]
        p_au = self.sc(self.fgg(self.afg(X)))            # [B,20]
        c5_gap = c5.mean(dim=(-2, -1))
        unified = self.unified(c5_gap, mesh)
        emo_logits, va = self.emotion(unified)
        out = {"au": p_au, "emotion_logits": emo_logits, "va": va, "mesh": mesh, "pose": pose}
        if return_feats:
            out["feat_c5"], out["feat_gx"] = c5_gap, gX
        if with_blendshapes:
            out["blendshapes"] = self.blendshape(gX, mesh)
        if with_gaze:
            eye_l, eye_r = self.gaze_eye_enc(c4, mesh)
            if return_feats:
                out["feat_eye"] = torch.cat([eye_l, eye_r], dim=-1)
            g = self.gaze(unified, eye_l, eye_r, pose, return_logits=gaze_logits)
            if gaze_logits:
                out["gaze"], out["gaze_logits"] = g
            else:
                out["gaze"] = g
        return out
