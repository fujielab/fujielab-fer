"""顔の検出: InsightFace の SCRFD（buffalo_l の det_10g）を onnxruntime で。

fujielab-db のベンチマーク（benchmark/facial_expression）が全モデルに渡した「共通の枠」と同じ検出器・同じ前処理
（長辺を det_size に合わせて縮小し右下を 0 で埋める、(x-127.5)/128、RGB）で、insightface の ``SCRFD.detect`` と
同じ枠を返す（insightface のパッケージには依存しない）。

重み: ``~/.insightface/models/buffalo_l/det_10g.onnx``（insightface が使う場所）→ 無ければ insightface の GitHub の
リリースから buffalo_l.zip を取得して det_10g.onnx だけを取り出す（md5 を確認）。ライセンスは insightface の
学習済みモデルの条件（非商用の研究用）。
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
    print(f"[fujielab_fer] SCRFD の重みを取得: {BUFFALO_L_URL}")
    urllib.request.urlretrieve(BUFFALO_L_URL, z)
    with zipfile.ZipFile(z) as zf:
        name = next(n for n in zf.namelist() if n.endswith("det_10g.onnx"))
        with zf.open(name) as src, open(p, "wb") as dst:
            dst.write(src.read())
    if _md5(p) != DET10G_MD5:
        p.unlink()
        raise RuntimeError("det_10g.onnx の md5 が一致しません")
    return str(p)


def _preload_tensorrt() -> bool:
    """pip の tensorrt（``tensorrt-cu13`` など）の libnvinfer を読み込む（onnxruntime の TensorRT EP が探せるように）。"""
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
    """TensorRT のエンジンの置き場所。onnxruntime のエンジンのファイル名は入力の大きさを含まず、別の大きさで作ると
    上書きされる（毎回数分〜十数分かけて作り直しになる）ので、det_size ごとにディレクトリを分ける。"""
    d = Path(os.environ.get("FUJIELAB_FER_CACHE", Path.home() / ".cache" / "fujielab_fer")) / "trt" / f"det{det_size}"
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


def _providers(device: str, backend: str, det_size: int, input_name: str = "input.1"):
    """backend: "tensorrt"（fp16、初回はエンジンの構築に数分）・"cuda"・"cpu"・"auto"（tensorrt が入っていれば tensorrt）。"""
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
        raise RuntimeError("TensorRT が使えません（pip install 'tensorrt-cu13<11' など、onnxruntime の EP に合う版を）")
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
    """``detect(frame_bgr) -> (boxes [M,4] xyxy, scores [M], kps [M,5,2])``（スコアの降順）。

    Args:
        det_size: 検出器の入力の大きさ（正方形の一辺）。640 がベンチマークと同じ。カメラの前の人のように顔が大きい
            ときは 320〜480 にすると速い（小さい顔を見落としやすくなる）
        thresh: スコアの閾値（insightface の既定 0.5）
        threads: onnxruntime のスレッドの数（省略時: GPU では 1、CPU では最大 8）
        backend: "auto"（TensorRT があれば TensorRT の fp16、無ければ CUDA）・"tensorrt"・"cuda"・"cpu"。
            TensorRT は初回にエンジンを作るのに数分〜十数分かかる（``~/.cache/fujielab_fer/trt/det<size>`` に保存して
            次からは数秒）。TensorRT は optional の依存（``uv sync --extra tensorrt``）
    """

    STRIDES = (8, 16, 32)
    NUM_ANCHORS = 2

    def __init__(self, weights: str | None = None, device: str = "cuda", det_size: int = 640, thresh: float = 0.5,
                 nms_thresh: float = 0.4, threads: int | None = None, backend: str = "auto"):
        import onnxruntime as ort

        ort.set_default_logger_severity(3)   # 形の検査などの無害な警告を出さない
        so = ort.SessionOptions()
        providers, self.backend = _providers(device, backend, int(det_size))
        if threads is None:   # GPU では 1（CPU の手間は小さい）、CPU では最大 8（1 本だと 640 で 180 ms、8 本で 31 ms）
            threads = 1 if self.backend in ("cuda", "tensorrt") else min(8, os.cpu_count() or 1)
        so.intra_op_num_threads = threads
        # 検出が終わった後もスレッドが空回りして CPU を占め、表情のモデル（torch）が遅くなるのを防ぐ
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
        # insightface の SCRFD.detect と同じ丸め（int で切り捨て、倍率は縦で決める）
        if h > w:
            nh, nw = S, int(S * w / h)
        else:
            nw, nh = S, int(S * h / w)
        scale = nh / h
        # insightface と同じ: 縦横比を保って縮小し、右下を 0 で埋める → (x - 127.5) / 128、BGR → RGB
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
