"""Inference definition of the py-feat Detectorv2 multitask model (face_multitask_v28).

Extracted from py-feat 2.1.3
(MIT License, Copyright (c) 2022 Jin Hyun Cheong, Tiankang Xie, Sophie Byrne, Eshin Jolly, Luke Chang;
``feat/multitask/model_v2.py``, ``heads_v3.py``, ``heads_v26.py``), keeping only the paths actually taken with the v28
settings (``use_head_v3=True``, ``drop_mefl=True``, ``gaze_eye_roi=True``, ``gaze_pose_6d=True``, ``gaze_bins=180``,
``n_blendshape=52``, ``mesh_normalized=True``). Weight key names are the same as in py-feat (loadable with
``load_state_dict(strict=True)``). The weights themselves (HF ``py-feat/face_multitask_v2``) are research-only.

Changes from the py-feat implementation (numerically identical up to bf16 rounding differences):

- **AFG**: the 20 per-AU 1x1 conv + BN + ReLU blocks are merged into one conv with BN folded in (512 -> 20x512).
  In v28, which does not use MEFL, only the mean of the spatial feature ``U`` is used, so only
  ``v = mean(ReLU(conv(x)))`` is computed.
- **Eye ROI**: Python list indexing such as ``mesh[:, [33, 133], :]`` builds an index tensor on the CPU and sends it to
  the GPU every time (= a sync, and not capturable by CUDA Graph), so the indices are kept as buffers.
- Training-only parts (``log_var_*``, dropout, the distill path) are omitted.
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
# names of the 52 MediaPipe blendshapes (ARKit) (same order as py-feat's MP_BLENDSHAPE_NAMES)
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
# MediaPipe 478 points -> dlib 68 points (py-feat's DLIB68_FROM_MP478)
DLIB68_FROM_MP478 = [
    127, 234, 93, 132, 58, 172, 136, 150, 176, 148, 152, 377, 400, 379, 365, 397, 356, 70, 63, 105, 66, 107, 336, 296,
    334, 293, 300, 168, 6, 195, 4, 240, 75, 1, 305, 460, 33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380, 61,
    39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87,
]
LEFT_EYE_CORNERS = (33, 133)
RIGHT_EYE_CORNERS = (362, 263)

# v28 settings (the parts of the config in the safetensors metadata that affect inference)
V28_CONFIG = dict(
    backbone="convnextv2_tiny.fcmae_ft_in22k_in1k", image_size=224, n_au=20, n_emotion=7, n_blendshape=52,
    afg_channels=512, knn_k=4, unified_lmk_dim=256, gaze_eye_dim=256, gaze_eye_roi_size=4, gaze_eye_box_frac=0.18,
    gaze_bins=180, gaze_bin_lo_deg=-180.0, gaze_bin_hi_deg=180.0,
)


def _mlp3(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


class AFG(nn.Module):
    """Per-AU features. Loads the same weights as py-feat's ``AFG`` (heads.N.0 = conv, heads.N.1 = BN); ``fuse()`` -> one conv."""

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
        # same init as py-feat (with 0, relu gradients are 0 and training stalls; matters for students whose width
        # cannot be copied from the teacher)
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
    """``cat(LN(GAP), LN(Linear(mesh_xy)))`` (py-feat's UnifiedFeatures and the front of BlendshapeHead)."""

    def __init__(self, in_ch: int, lmk_dim: int = 256):
        super().__init__()
        self.proj_lmk = nn.Linear(N_MESH * 2, lmk_dim)
        self.norm_bb = nn.LayerNorm(in_ch)
        self.norm_lmk = nn.LayerNorm(lmk_dim)

    def fuse(self, gap, mesh):
        # in fp16, large proj_lmk outputs overflow and LayerNorm gives NaN (early in training), so use fp32 here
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
        # square centered at the midpoint of the eye corners (both eyes in one roi_align; py-feat calls it twice)
        mesh_px = mesh01[:, :, :2].detach() * self.image_size
        c = mesh_px[:, self.corner_idx.view(-1), :].view(B, 2, 2, 2).mean(dim=2)      # [B, 2(eye), 2(xy)]
        idx = torch.arange(B, device=feat.device, dtype=c.dtype).view(B, 1, 1).expand(B, 2, 1)
        boxes = torch.cat([idx, c - self.half, c + self.half], dim=-1)                 # [B, 2, 5]
        boxes = boxes.transpose(0, 1).reshape(2 * B, 5)                                  # B left eyes -> B right eyes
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
    """Inference path of py-feat GazeHeadV26 (eye ROI, 6D head pose, L2CS-style 180 bins)."""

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
    """Input ``[B,3,224,224]`` (ImageNet-normalized) -> dict (the inference part of py-feat's MEGraphAUv2.forward output)."""

    def __init__(self, cfg: dict | None = None, pretrained_backbone: bool = False, drop_path_rate: float = 0.0):
        """``cfg`` overrides ``V28_CONFIG``. Setting ``backbone`` to another timm model
        (e.g. ``convnextv2_atto.fcmae_ft_in1k``) gives a lighter model with the same heads (a distillation student)."""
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
        """With ``return_feats=True``, also return the input vectors to each head (for (2) of the face feature
        extractor): ``feat_c5`` (spatial mean of the last backbone stage, to the expression, VA and gaze heads),
        ``feat_gx`` (spatial mean of proj, to the mesh, pose and blendshape heads), ``feat_eye`` (left/right eye ROI
        features, to the gaze head)."""
        c4, c5 = self.backbone(x)
        X = self.proj(c5)
        gX = X.mean(dim=(-2, -1))
        mesh = self.lmk(gX)                              # [B,478,3], 0-1 on the chip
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
