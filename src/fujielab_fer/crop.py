"""Face box -> 256x256 chip (reproduces py-feat's ``extract_face_square_pad_torch`` with cv2 on the CPU).

py-feat Detectorv2 cropping: scale the box by 1.2 -> square on the long side (same scale in x and y) -> bilinear
resize to 256x256; the part of the box outside the frame is filled by reflection. Output pixel j is sampled at the
source coordinate ``origin + (j + 0.5) * side / 256`` (pixel centers at integer coordinates). This is a single affine
transform, so it can be written with ``cv2.warpAffine`` (``WARP_INVERSE_MAP``, ``BORDER_REFLECT`` = the same folding as
grid_sample's reflection with align_corners=False).
Much lighter than py-feat's approach of sending the whole frame to the GPU as float (about 0.1 ms per face).
"""

from __future__ import annotations

import cv2
import numpy as np

from .engine import CHIP_SIZE, EXPAND_BBOX


def square_region(box, expand: float = EXPAND_BBOX) -> tuple[float, float, float]:
    """xyxy box -> square to crop (origin_x, origin_y, side)."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    side = max(max(x2 - x1, y2 - y1) * expand, 1.0)
    return (x1 + x2) / 2 - side / 2, (y1 + y2) / 2 - side / 2, side


def crop_chip(frame: np.ndarray, box, size: int = CHIP_SIZE, expand: float = EXPAND_BBOX,
              out: np.ndarray | None = None) -> tuple[np.ndarray, tuple[float, float, float]]:
    """One face chip from frame (uint8, HWC): (chip uint8 size x size, same channel order as frame, (origin_x, origin_y, side))."""
    ox, oy, side = square_region(box, expand)
    s = side / size
    M = np.array([[s, 0.0, ox + 0.5 * s], [0.0, s, oy + 0.5 * s]], np.float64)
    chip = cv2.warpAffine(frame, M, (size, size), dst=out, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT)
    return chip, (ox, oy, side)


def crop_chips(frame: np.ndarray, boxes, size: int = CHIP_SIZE, expand: float = EXPAND_BBOX):
    """Multiple faces. (chips [N,size,size,3], regions [N,3])."""
    n = len(boxes)
    chips = np.empty((n, size, size, 3), np.uint8)
    regions = np.empty((n, 3), np.float64)
    for i, b in enumerate(boxes):
        _, regions[i] = crop_chip(frame, b, size, expand, out=chips[i])
    return chips, regions


def crop_chips_torch(frames, boxes, size: int = CHIP_SIZE, expand: float = EXPAND_BBOX, frame_idx=None):
    """Crop chips from frames on the GPU (as py-feat's ``extract_face_square_pad_torch``: bilinear, reflection padding).

    frames: ``[B,C,H,W]`` (uint8 or float, values as is), boxes: ``[N,4]`` xyxy, frame_idx: ``[N]`` (default
    0..N-1) -> (chips ``[N,C,size,size]`` float32, regions ``[N,3]`` = (origin_x, origin_y, side)).
    Used to crop without moving frames back to the CPU when extracting features from whole videos (facefeat).
    """
    import torch
    import torch.nn.functional as F

    _, _, H, W = frames.shape
    boxes = boxes.to(frames.device, torch.float32)
    N = boxes.shape[0]
    x1, y1, x2, y2 = boxes.unbind(-1)
    side = (torch.maximum(x2 - x1, y2 - y1) * expand).clamp(min=1.0)
    ox, oy = (x1 + x2) / 2 - side / 2, (y1 + y2) / 2 - side / 2
    j = (torch.arange(size, device=frames.device, dtype=torch.float32) + 0.5) / size
    gx = ox[:, None, None] + j[None, None, :] * side[:, None, None]          # [N,1,S]
    gy = oy[:, None, None] + j[None, :, None] * side[:, None, None]          # [N,S,1]
    grid = torch.stack([(2 * (gx + 0.5) / W - 1).expand(N, size, size),
                        (2 * (gy + 0.5) / H - 1).expand(N, size, size)], dim=-1)
    idx = torch.arange(N, device=frames.device) if frame_idx is None else frame_idx.to(frames.device)
    chips = F.grid_sample(frames[idx].float(), grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    return chips, torch.stack([ox, oy, side], dim=-1)
