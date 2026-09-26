"""顔の枠 → 256×256 のチップ（py-feat の ``extract_face_square_pad_torch`` を CPU の cv2 で再現）。

py-feat Detectorv2 の切り出し: 枠を 1.2 倍 → 長辺の正方形（縦横同じ倍率）→ 256×256 に双線形で縮小、
枠がフレームの外に出た部分は反射で埋める。出力の画素 j は元の画素の座標 ``origin + (j + 0.5) * side / 256``
（画素の中心が整数の座標）から取る。これは 1 回のアフィン変換なので ``cv2.warpAffine``
（``WARP_INVERSE_MAP``・``BORDER_REFLECT`` = grid_sample の reflection・align_corners=False と同じ折り返し）で書ける。
フレーム全体を GPU に送って float にする py-feat のやり方より、ずっと軽い（1 顔 0.1 ms 程度）。
"""

from __future__ import annotations

import cv2
import numpy as np

from .engine import CHIP_SIZE, EXPAND_BBOX


def square_region(box, expand: float = EXPAND_BBOX) -> tuple[float, float, float]:
    """xyxy の枠 → 切り出す正方形 (origin_x, origin_y, side)。"""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    side = max(max(x2 - x1, y2 - y1) * expand, 1.0)
    return (x1 + x2) / 2 - side / 2, (y1 + y2) / 2 - side / 2, side


def crop_chip(frame: np.ndarray, box, size: int = CHIP_SIZE, expand: float = EXPAND_BBOX,
              out: np.ndarray | None = None) -> tuple[np.ndarray, tuple[float, float, float]]:
    """frame（uint8、HWC）から 1 顔のチップ（uint8、size×size、色の並びは frame と同じ）と (origin_x, origin_y, side)。"""
    ox, oy, side = square_region(box, expand)
    s = side / size
    M = np.array([[s, 0.0, ox + 0.5 * s], [0.0, s, oy + 0.5 * s]], np.float64)
    chip = cv2.warpAffine(frame, M, (size, size), dst=out, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT)
    return chip, (ox, oy, side)


def crop_chips(frame: np.ndarray, boxes, size: int = CHIP_SIZE, expand: float = EXPAND_BBOX):
    """複数の顔。(chips [N,size,size,3], regions [N,3])。"""
    n = len(boxes)
    chips = np.empty((n, size, size, 3), np.uint8)
    regions = np.empty((n, 3), np.float64)
    for i, b in enumerate(boxes):
        _, regions[i] = crop_chip(frame, b, size, expand, out=chips[i])
    return chips, regions
