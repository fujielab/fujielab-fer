"""上位の API: フレーム（BGR）→ 顔ごとの表情・valence/arousal・AU・視線・頭部姿勢・ランドマーク。

    from fujielab_fer import FaceExpressionRecognizer
    fer = FaceExpressionRecognizer()          # GPU があれば GPU
    for face in fer(frame_bgr):
        print(face.emotion_label, face.valence, face.au["AU12"])

自前の検出器があるときは ``fer(frame, boxes=[[x1, y1, x2, y2], ...])`` で検出を飛ばせる。
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np

from .crop import crop_chips
from .engine import AU_NAMES, BLENDSHAPE_NAMES, DLIB68_FROM_MP478, EMOTION_NAMES, MultitaskEngine, RawOutput

# 予測したメッシュの外接矩形 → SCRFD の枠（tools/fit_mesh_to_box.py で RAF-DB・AffectNet の顔から推定）。
# 追跡（detect_interval > 1）で、検出しないフレームの枠を前のフレームのメッシュから作るのに使う。
# 中心のずれ（メッシュの外接矩形の長辺を 1 として）と、幅・高さの倍率の中央値（RAF-DB の 400 顔）。
# この枠と SCRFD の枠の IoU は中央値 0.92、この枠で推論し直したときの表情の確率の差は中央値 0.02。
MESH_TO_BOX = {"dcx": 0.0021, "dcy": -0.0613, "sw": 0.9772, "sh": 1.1578}


@dataclass
class FaceResult:
    """1 顔の結果。座標はすべて入力フレームの画素。角度はラジアン。

    - ``emotion_probs``: 7 表情の確率（``EMOTION_NAMES`` の順: neutral, happy, sad, surprise, fear, disgust, anger）
    - ``valence``・``arousal``: -1〜1
    - ``au_probs``: 20 AU の有無の確率（``AU_NAMES`` の順）
    - ``gaze``: (pitch, yaw)。py-feat の Fex と同じ向き（pitch は上が正、yaw は本人の右が正）
    - ``head_pose``: (pitch, roll, yaw)。py-feat の Fex と同じ向き（pitch は上、roll・yaw は本人の右が正）
    - ``mesh``: MediaPipe の 478 点（x, y はフレームの画素、z はチップの一辺を 1 とした奥行きの目安）
    - ``landmarks68``: dlib の 68 点（``mesh`` から取り出したもの）
    """

    box: np.ndarray
    score: float
    emotion_probs: np.ndarray
    valence: float
    arousal: float
    au_probs: np.ndarray
    gaze: np.ndarray
    head_pose: np.ndarray
    mesh: np.ndarray
    blendshape_values: np.ndarray
    kps: np.ndarray | None = None
    track_id: int = -1
    detected: bool = True          # False: 検出せず、前のフレームのメッシュから枠を作った

    @property
    def emotion_label(self) -> str:
        return EMOTION_NAMES[int(np.argmax(self.emotion_probs))]

    @property
    def emotion(self) -> dict[str, float]:
        return dict(zip(EMOTION_NAMES, map(float, self.emotion_probs)))

    @property
    def au(self) -> dict[str, float]:
        return dict(zip(AU_NAMES, map(float, self.au_probs)))

    @property
    def blendshapes(self) -> dict[str, float]:
        return dict(zip(BLENDSHAPE_NAMES, map(float, self.blendshape_values)))

    @property
    def landmarks68(self) -> np.ndarray:
        return self.mesh[DLIB68_FROM_MP478, :2]

    def to_dict(self, mesh: bool = False) -> dict:
        """JSON にできる dict（他のモジュールへ送る用）。"""
        d = {"box": [float(v) for v in self.box], "score": float(self.score), "track_id": self.track_id,
             "detected": self.detected, "emotion": self.emotion, "emotion_label": self.emotion_label,
             "valence": float(self.valence), "arousal": float(self.arousal), "au": self.au,
             "gaze": {"pitch": float(self.gaze[0]), "yaw": float(self.gaze[1])},
             "head_pose": {"pitch": float(self.head_pose[0]), "roll": float(self.head_pose[1]),
                           "yaw": float(self.head_pose[2])},
             "blendshapes": self.blendshapes}
        if mesh:
            d["mesh"] = self.mesh.tolist()
        return d


def decode(raw: RawOutput, boxes, scores, regions, kps=None) -> list[FaceResult]:
    """推論器の出力（チップの座標）→ フレームの座標の :class:`FaceResult`。py-feat の Detectorv2.forward と同じ変換。"""
    out = []
    for i in range(len(boxes)):
        ox, oy, side = regions[i]
        m = raw.mesh[i].astype(np.float64)
        mesh = np.stack([m[:, 0] * side + ox, m[:, 1] * side + oy, m[:, 2]], axis=1)
        p = raw.pose[i]
        g = raw.gaze[i]
        out.append(FaceResult(
            box=np.asarray(boxes[i], np.float64)[:4], score=float(scores[i]) if scores is not None else float("nan"),
            emotion_probs=raw.emotion[i], valence=float(raw.va[i, 0]), arousal=float(raw.va[i, 1]),
            au_probs=raw.au[i],
            gaze=np.array([-g[1], g[0]]),                       # (pitch 上が正, yaw)
            head_pose=np.array([-p[0], -p[2], p[1]]),           # (pitch, roll, yaw)
            mesh=mesh, blendshape_values=raw.blendshapes[i],
            kps=None if kps is None else kps[i]))
    return out


def mesh_to_box(mesh: np.ndarray) -> np.ndarray:
    """フレームの座標のメッシュ → SCRFD に相当する枠（追跡用）。"""
    x0, y0 = mesh[:, 0].min(), mesh[:, 1].min()
    x1, y1 = mesh[:, 0].max(), mesh[:, 1].max()
    w, h = x1 - x0, y1 - y0
    s = max(w, h)
    cx = (x0 + x1) / 2 + MESH_TO_BOX["dcx"] * s
    cy = (y0 + y1) / 2 + MESH_TO_BOX["dcy"] * s
    bw, bh = w * MESH_TO_BOX["sw"], h * MESH_TO_BOX["sh"]
    return np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


@dataclass
class _Track:
    tid: int
    box: np.ndarray
    last: FaceResult | None = None
    ema: dict = field(default_factory=dict)


class FaceExpressionRecognizer:
    """検出（SCRFD）→ 切り出し → py-feat v28 → フレームの座標、をまとめたもの。

    Args:
        device: "cuda"・"cuda:1"・"cpu"
        det_size: 検出器の入力の一辺（640 = ベンチマークと同じ。カメラの前の大きな顔なら 320 で十分速い）
        det_thresh: 検出のスコアの閾値
        max_faces: 顔の数の上限（0 = 無制限。大きい順に残す）
        detect_interval: 何フレームに 1 回検出するか（1 = 毎フレーム）。間のフレームは前のフレームで予測した
            メッシュから枠を作って追跡する（検出の分だけ速い。新しく現れた顔は次の検出まで出ない）
        box_smoothing: 枠の EMA の係数（今のフレームの重み。0 = なし、例 0.6）。静止した顔での揺れを抑える
        output_smoothing: 表情・VA・AU などの出力の EMA の係数（今のフレームの重み。0 = なし）
        compile: 表情のモデルに torch.compile を使う（CUDA の既定は True。初回に十数秒〜1 分半かかる）
        with_gaze / with_blendshapes: 視線・ブレンドシェイプを出すか（False にすると少し速い）
        max_batch: 一度に推論する顔の数
        weights / det_weights: 重みのパス（省略時は自動で取得）
    """

    def __init__(self, device: str | None = None, det_size: int = 640, det_thresh: float = 0.5, max_faces: int = 0,
                 detect_interval: int = 1, box_smoothing: float = 0.0, output_smoothing: float = 0.0,
                 compile: bool | None = None, with_gaze: bool = True, with_blendshapes: bool = True,
                 max_batch: int = 8, weights: str | None = None, det_weights: str | None = None,
                 det_backend: str = "auto", warmup: bool = True):
        import torch

        from .detector import SCRFD

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        is_cuda = device.startswith("cuda")
        if compile is None:
            compile = is_cuda
        self.engine = MultitaskEngine(weights, device=device, max_batch=max_batch, with_gaze=with_gaze,
                                      with_blendshapes=with_blendshapes, compile=compile)
        self.detector = SCRFD(det_weights, device=device, det_size=det_size, thresh=det_thresh, backend=det_backend)
        self.max_faces = max_faces
        self.detect_interval = max(1, int(detect_interval))
        self.box_smoothing = box_smoothing
        self.output_smoothing = output_smoothing
        self._tracks: list[_Track] = []
        self._next_id = 0
        self._frame_no = 0
        self.timings: dict[str, float] = {}
        if warmup:
            self.warmup()

    def warmup(self):
        """torch.compile・CUDA Graph・検出器の準備を先に済ませる。"""
        self.engine.warmup()
        self.detector.detect(np.zeros((480, 640, 3), np.uint8))

    # ------------------------------------------------------------------
    def reset(self):
        """追跡の状態を消す（別の動画に切り替えるとき）。"""
        self._tracks, self._frame_no = [], 0

    def session(self, **overrides) -> FaceExpressionRecognizer:
        """モデル・検出器を共有し、追跡・平滑化の状態だけを別に持つ複製（複数のカメラ・接続を 1 つのモデルで）。

        ``overrides`` で ``detect_interval``・``box_smoothing``・``output_smoothing``・``max_faces`` を変えられる。
        推論器はロックで直列化されるので、別のスレッドから同時に呼んでもよい。
        """
        s = copy.copy(self)
        s._tracks, s._next_id, s._frame_no, s.timings = [], 0, 0, {}
        for k, v in overrides.items():
            if k not in ("detect_interval", "box_smoothing", "output_smoothing", "max_faces"):
                raise TypeError(f"session() に渡せない引数: {k}")
            setattr(s, k, max(1, int(v)) if k == "detect_interval" else v)
        return s

    def detect(self, frame):
        boxes, scores, kps = self.detector.detect(frame, max_num=self.max_faces)
        return boxes, scores, kps

    def analyze_boxes(self, frame: np.ndarray, boxes, scores=None, kps=None) -> list[FaceResult]:
        """与えた枠（xyxy）の顔だけを推定する（検出・追跡なし）。"""
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4) if len(boxes) else np.zeros((0, 4))
        if len(boxes) == 0:
            return []
        t0 = time.perf_counter()
        chips, regions = crop_chips(frame, boxes)
        t1 = time.perf_counter()
        raw = self.engine.run(chips)
        t2 = time.perf_counter()
        self.timings.update(crop=(t1 - t0) * 1000, model=(t2 - t1) * 1000)
        return decode(raw, boxes, scores, regions, kps)

    def __call__(self, frame: np.ndarray, boxes=None) -> list[FaceResult]:
        """1 フレームを処理する。``boxes`` を与えると検出・追跡をせずにその枠を使う。"""
        if boxes is not None:
            return self.analyze_boxes(frame, boxes)
        t0 = time.perf_counter()
        run_det = (self._frame_no % self.detect_interval == 0) or not self._tracks
        self._frame_no += 1
        if run_det:
            boxes, scores, kps = self.detect(frame)
            detected = np.ones(len(boxes), bool)
        else:
            boxes = np.array([mesh_to_box(t.last.mesh) for t in self._tracks]) if self._tracks else np.zeros((0, 4))
            scores = np.array([t.last.score for t in self._tracks])
            kps = None
            detected = np.zeros(len(boxes), bool)
        t1 = time.perf_counter()
        self.timings["detect"] = (t1 - t0) * 1000 if run_det else 0.0
        tids, boxes = self._associate(boxes, run_det)
        faces = self.analyze_boxes(frame, boxes, scores, kps)
        for f, tid, d in zip(faces, tids, detected):
            f.track_id, f.detected = int(tid), bool(d)
        self._update_tracks(faces)
        self.timings["total"] = (time.perf_counter() - t0) * 1000
        return faces

    # ------------------------------------------------------------------ 追跡
    def _associate(self, boxes, run_det):
        """検出した枠を前のフレームの顔と IoU で対応づけ、ID を振る。枠の EMA もここで掛ける。"""
        if not run_det:
            return [t.tid for t in self._tracks], boxes
        tids, out = [], np.array(boxes, np.float64).copy()
        used = set()
        for i, b in enumerate(boxes):
            best, bi = 0.3, -1
            for j, t in enumerate(self._tracks):
                if j in used:
                    continue
                v = _iou(b, t.box)
                if v > best:
                    best, bi = v, j
            if bi >= 0:
                used.add(bi)
                t = self._tracks[bi]
                tids.append(t.tid)
                if self.box_smoothing > 0:
                    a = self.box_smoothing
                    out[i] = a * out[i] + (1 - a) * t.box
            else:
                tids.append(self._next_id)
                self._next_id += 1
        return tids, out

    def _update_tracks(self, faces: list[FaceResult]):
        old = {t.tid: t for t in self._tracks}
        new = []
        a = self.output_smoothing
        for f in faces:
            t = old.get(f.track_id) or _Track(f.track_id, f.box)
            t.box = f.box
            if a > 0 and t.last is not None:
                for k in ("emotion_probs", "au_probs", "gaze", "head_pose", "blendshape_values"):
                    v = a * getattr(f, k) + (1 - a) * getattr(t.last, k)
                    setattr(f, k, v)
                f.valence = a * f.valence + (1 - a) * t.last.valence
                f.arousal = a * f.arousal + (1 - a) * t.last.arousal
            t.last = f
            new.append(t)
        self._tracks = new
