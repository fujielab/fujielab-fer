"""Face detection: InsightFace SCRFD (det_10g from buffalo_l) on onnxruntime.

Uses the same detector and preprocessing as the "common boxes" that the fujielab-db benchmark
(benchmark/facial_expression) fed to all models (resize so the long side fits det_size and zero-pad the bottom right,
(x-127.5)/128, RGB), and returns the same boxes as insightface's ``SCRFD.detect`` (without depending on the insightface
package).

Weights: ``~/.insightface/models/buffalo_l/det_10g.onnx`` (where insightface keeps them) -> if missing, download
buffalo_l.zip from the insightface GitHub release and extract only det_10g.onnx (md5 checked). Licensed under the
terms of insightface's pretrained models (non-commercial research use only).
"""

from __future__ import annotations

import hashlib
import os
import zipfile
from pathlib import Path

import cv2
import numpy as np

DET10G_MD5 = "4c10eef5c9e168357a16fdd580fa8371"
BUFFALO_L_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"


def _md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def resolve_det_weights(path: str | None = None) -> str:
    path = path or os.environ.get("FUJIELAB_FER_DET_WEIGHTS")
    if path:
        return path
    root = Path(os.environ.get("INSIGHTFACE_HOME", Path.home() / ".insightface")) / "models" / "buffalo_l"
    p = root / "det_10g.onnx"
    if p.exists():
        return str(p)
    import urllib.request

    root.mkdir(parents=True, exist_ok=True)
    z = root.parent / "buffalo_l.zip"
    print(f"[fujielab_fer] downloading SCRFD weights: {BUFFALO_L_URL}")
    urllib.request.urlretrieve(BUFFALO_L_URL, z)
    with zipfile.ZipFile(z) as zf:
        name = next(n for n in zf.namelist() if n.endswith("det_10g.onnx"))
        with zf.open(name) as src, open(p, "wb") as dst:
            dst.write(src.read())
    if _md5(p) != DET10G_MD5:
        p.unlink()
        raise RuntimeError("md5 mismatch for det_10g.onnx")
    return str(p)


def _preload_tensorrt() -> bool:
    """Load libnvinfer from pip tensorrt (``tensorrt-cu13`` etc.) so that onnxruntime's TensorRT EP can find it."""
    try:
        import ctypes
        import glob

        import tensorrt_libs
    except ImportError:
        return False
    d = os.path.dirname(tensorrt_libs.__file__)
    libs = sorted(glob.glob(os.path.join(d, "libnvinfer*.so*")), key=lambda f: ("plugin" in f, "parser" in f))
    try:
        for f in libs:
            ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        return False
    return bool(libs)


def trt_cache_dir(det_size: int) -> str:
    """Where TensorRT engines are cached. onnxruntime's engine file name does not include the input size, so building
    with another size overwrites it (a rebuild of several to ~15 minutes every time); use one directory per det_size."""
    d = Path(os.environ.get("FUJIELAB_FER_CACHE", Path.home() / ".cache" / "fujielab_fer")) / "trt" / f"det{det_size}"
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


def _providers(device: str, backend: str, det_size: int, input_name: str = "input.1"):
    """backend: "tensorrt" (fp16, engine build takes minutes on first run), "cuda", "cpu", "auto" (tensorrt if installed)."""
    import onnxruntime as ort

    if backend == "cpu" or not device.startswith("cuda"):
        return ["CPUExecutionProvider"], "cpu"
    dev_id = int(device.split(":")[1]) if ":" in device else 0
    cuda = ("CUDAExecutionProvider", {"device_id": dev_id, "cudnn_conv_algo_search": "HEURISTIC"})
    if backend in ("auto", "tensorrt") and _preload_tensorrt() \
            and "TensorrtExecutionProvider" in ort.get_available_providers():
        shp = f"{input_name}:1x3x{det_size}x{det_size}"
        trt = ("TensorrtExecutionProvider", {
            "device_id": dev_id, "trt_fp16_enable": True, "trt_engine_cache_enable": True,
            "trt_engine_cache_path": trt_cache_dir(det_size), "trt_timing_cache_enable": True,
            "trt_timing_cache_path": trt_cache_dir(det_size),
            "trt_profile_min_shapes": shp, "trt_profile_opt_shapes": shp, "trt_profile_max_shapes": shp})
        return [trt, cuda, "CPUExecutionProvider"], "tensorrt"
    if backend == "tensorrt":
        raise RuntimeError("TensorRT is not available (install a version matching the onnxruntime EP, "
                           "e.g. pip install 'tensorrt-cu13<11')")
    if "CUDAExecutionProvider" in ort.get_available_providers():
        return [cuda, "CPUExecutionProvider"], "cuda"
    return ["CPUExecutionProvider"], "cpu"


def nms(dets: np.ndarray, thresh: float) -> list[int]:
    x1, y1, x2, y2, s = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = s.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1, yy1 = np.maximum(x1[i], x1[order[1:]]), np.maximum(y1[i], y1[order[1:]])
        xx2, yy2 = np.minimum(x2[i], x2[order[1:]]), np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        order = order[np.where(inter / (areas[i] + areas[order[1:]] - inter) <= thresh)[0] + 1]
    return keep


class SCRFD:
    """``detect(frame_bgr) -> (boxes [M,4] xyxy, scores [M], kps [M,5,2])`` (in descending order of score).

    Args:
        det_size: detector input size (side of the square). 640 matches the benchmark. When faces are large, as with a
            person in front of a camera, 320-480 is faster (small faces are more likely to be missed)
        thresh: score threshold (insightface default 0.5)
        threads: number of onnxruntime threads (default: 1 on GPU, up to 8 on CPU)
        backend: "auto" (TensorRT fp16 if TensorRT is available, otherwise CUDA), "tensorrt", "cuda", "cpu".
            TensorRT takes several to ~15 minutes to build the engine on first run (cached in
            ``~/.cache/fujielab_fer/trt/det<size>``, a few seconds after that). TensorRT is an optional dependency
            (``uv sync --extra tensorrt``)
    """

    STRIDES = (8, 16, 32)
    NUM_ANCHORS = 2

    def __init__(self, weights: str | None = None, device: str = "cuda", det_size: int = 640, thresh: float = 0.5,
                 nms_thresh: float = 0.4, threads: int | None = None, backend: str = "auto"):
        import onnxruntime as ort

        ort.set_default_logger_severity(3)   # suppress harmless warnings such as shape checks
        so = ort.SessionOptions()
        providers, self.backend = _providers(device, backend, int(det_size))
        if threads is None:   # 1 on GPU (little CPU work), up to 8 on CPU (at 640: 180 ms with 1 thread, 31 ms with 8)
            threads = 1 if self.backend in ("cuda", "tensorrt") else min(8, os.cpu_count() or 1)
        so.intra_op_num_threads = threads
        # keep threads from spinning on the CPU after detection, which slows down the expression model (torch)
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(resolve_det_weights(weights), so, providers=providers)
        self.input_name = self.sess.get_inputs()[0].name
        self.output_names = [o.name for o in self.sess.get_outputs()]
        self.det_size, self.thresh, self.nms_thresh = int(det_size), thresh, nms_thresh
        self._centers: dict = {}
        self._blob = np.zeros((1, 3, self.det_size, self.det_size), np.float32)

    @property
    def providers(self):
        return self.sess.get_providers()

    def _anchor_centers(self, h, w, stride):
        key = (h, w, stride)
        c = self._centers.get(key)
        if c is None:
            c = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32)
            c = (c * stride).reshape(-1, 2)
            c = np.stack([c] * self.NUM_ANCHORS, axis=1).reshape(-1, 2)
            self._centers[key] = c
        return c

    def detect(self, img: np.ndarray, max_num: int = 0):
        S = self.det_size
        h, w = img.shape[:2]
        # same rounding as insightface SCRFD.detect (truncate with int, scale determined by height)
        if h > w:
            nh, nw = S, int(S * w / h)
        else:
            nw, nh = S, int(S * h / w)
        scale = nh / h
        # same as insightface: resize keeping aspect ratio, zero-pad bottom right -> (x - 127.5) / 128, BGR -> RGB
        resized = cv2.resize(img, (nw, nh))
        blob = self._blob
        blob.fill(-127.5 / 128.0)
        blob[0, :, :nh, :nw] = ((resized[:, :, ::-1].astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)
        outs = self.sess.run(self.output_names, {self.input_name: blob})
        fmc = len(self.STRIDES)
        scores_l, boxes_l, kps_l = [], [], []
        for i, st in enumerate(self.STRIDES):
            sc = outs[i][:, 0]
            pos = np.where(sc >= self.thresh)[0]
            if len(pos) == 0:
                continue
            ctr = self._anchor_centers(S // st, S // st, st)[pos]
            bd = outs[i + fmc][pos] * st
            kd = outs[i + 2 * fmc][pos] * st
            boxes_l.append(np.concatenate([ctr - bd[:, :2], ctr + bd[:, 2:]], axis=1))
            kps_l.append(ctr[:, None, :] + kd.reshape(-1, 5, 2))
            scores_l.append(sc[pos])
        if not scores_l:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros((0, 5, 2), np.float32)
        scores = np.concatenate(scores_l)
        boxes = np.concatenate(boxes_l) / scale
        kps = np.concatenate(kps_l) / scale
        order = scores.argsort()[::-1]
        dets = np.hstack([boxes, scores[:, None]]).astype(np.float32)[order]
        keep = nms(dets, self.nms_thresh)
        boxes, scores, kps = dets[keep, :4], dets[keep, 4], kps[order][keep]
        if max_num and len(boxes) > max_num:
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            sel = np.sort(np.argsort(area)[::-1][:max_num])
            boxes, scores, kps = boxes[sel], scores[sel], kps[sel]
        return boxes, scores, kps.astype(np.float32)
