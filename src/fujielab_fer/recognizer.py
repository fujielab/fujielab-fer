"""High-level API: frame (BGR) -> per-face expression, valence/arousal, AUs, gaze, head pose and landmarks.

    from fujielab_fer import FaceExpressionRecognizer
    fer = FaceExpressionRecognizer()          # GPU if available
    for face in fer(frame_bgr):
        print(face.emotion_label, face.valence, face.au["AU12"])

If you have your own detector, ``fer(frame, boxes=[[x1, y1, x2, y2], ...])`` skips detection.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np

from .crop import crop_chips
from .engine import AU_NAMES, BLENDSHAPE_NAMES, DLIB68_FROM_MP478, EMOTION_NAMES, MultitaskEngine, RawOutput

# Bounding rectangle of the predicted mesh -> SCRFD box (estimated from RAF-DB and AffectNet faces with
# tools/fit_mesh_to_box.py). Used in tracking (detect_interval > 1) to build boxes for non-detection frames from the
# previous frame's mesh. Median center offset (relative to the long side of the mesh rectangle = 1) and median
# width/height scales (400 RAF-DB faces).
# Median IoU of this box with the SCRFD box is 0.92; median difference in expression probabilities when re-running
# inference with this box is 0.02.
MESH_TO_BOX = {"dcx": 0.0021, "dcy": -0.0613, "sw": 0.9772, "sh": 1.1578}


@dataclass
class FaceResult:
    """Result for one face. All coordinates are in input-frame pixels. Angles are in radians.

    - ``emotion_probs``: probabilities of 7 expressions (``EMOTION_NAMES`` order: neutral, happy, sad, surprise, fear, disgust, anger)
    - ``valence``, ``arousal``: -1 to 1
    - ``au_probs``: occurrence probabilities of 20 AUs (``AU_NAMES`` order)
    - ``gaze``: (pitch, yaw). Same orientation as py-feat's Fex (pitch positive up, yaw positive to the subject's right)
    - ``head_pose``: (pitch, roll, yaw). Same orientation as py-feat's Fex (pitch positive up, roll/yaw positive to the subject's right)
    - ``mesh``: MediaPipe 478 points (x, y in frame pixels, z a rough depth with the chip side = 1)
    - ``landmarks68``: dlib 68 points (taken from ``mesh``)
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
    detected: bool = True          # False: not detected; box built from the previous frame's mesh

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
        """JSON-serializable dict (for sending to other modules)."""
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
    """Engine output (chip coordinates) -> :class:`FaceResult` in frame coordinates. Same conversion as py-feat's Detectorv2.forward."""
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
            gaze=np.array([-g[1], g[0]]),                       # (pitch up positive, yaw)
            head_pose=np.array([-p[0], -p[2], p[1]]),           # (pitch, roll, yaw)
            mesh=mesh, blendshape_values=raw.blendshapes[i],
            kps=None if kps is None else kps[i]))
    return out


def mesh_to_box(mesh: np.ndarray) -> np.ndarray:
    """Mesh in frame coordinates -> SCRFD-equivalent box (for tracking)."""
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
    """Detection (SCRFD) -> cropping -> py-feat v28 -> frame coordinates, all in one.

    Args:
        device: "cuda", "cuda:1", "cpu"
        det_size: detector input side (640 = same as the benchmark; for large faces in front of a camera, 320 is fast enough)
        det_thresh: detection score threshold
        max_faces: max number of faces (0 = unlimited; the largest are kept)
        detect_interval: run detection once every this many frames (1 = every frame). Frames in between are tracked
            with boxes built from the mesh predicted on the previous frame (faster by the detection cost; newly
            appearing faces show up only at the next detection)
        box_smoothing: EMA coefficient for boxes (weight of the current frame; 0 = none, e.g. 0.6). Reduces jitter on still faces
        output_smoothing: EMA coefficient for outputs such as expression, VA and AUs (weight of the current frame; 0 = none)
        compile: use torch.compile for the expression model (default True on CUDA; first run takes ~10 s to 1.5 min)
        with_gaze / with_blendshapes: whether to output gaze / blendshapes (False is slightly faster)
        max_batch: number of faces inferred at once
        weights / det_weights: paths to the weights (downloaded automatically if omitted)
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
        """Prepare torch.compile, CUDA Graph and the detector ahead of time."""
        self.engine.warmup()
        self.detector.detect(np.zeros((480, 640, 3), np.uint8))

    # ------------------------------------------------------------------
    def reset(self):
        """Clear the tracking state (when switching to another video)."""
        self._tracks, self._frame_no = [], 0

    def session(self, **overrides) -> FaceExpressionRecognizer:
        """A copy that shares the model and detector but has its own tracking/smoothing state (multiple cameras or
        connections with one model).

        ``overrides`` can change ``detect_interval``, ``box_smoothing``, ``output_smoothing`` and ``max_faces``.
        The engine is serialized by a lock, so it is safe to call concurrently from different threads.
        """
        s = copy.copy(self)
        s._tracks, s._next_id, s._frame_no, s.timings = [], 0, 0, {}
        for k, v in overrides.items():
            if k not in ("detect_interval", "box_smoothing", "output_smoothing", "max_faces"):
                raise TypeError(f"invalid argument for session(): {k}")
            setattr(s, k, max(1, int(v)) if k == "detect_interval" else v)
        return s

    def detect(self, frame):
        boxes, scores, kps = self.detector.detect(frame, max_num=self.max_faces)
        return boxes, scores, kps

    def analyze_boxes(self, frame: np.ndarray, boxes, scores=None, kps=None) -> list[FaceResult]:
        """Estimate only the faces in the given boxes (xyxy) (no detection or tracking)."""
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
        """Process one frame. If ``boxes`` is given, use those boxes without detection or tracking."""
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

    # ------------------------------------------------------------------ tracking
    def _associate(self, boxes, run_det):
        """Match detected boxes to the previous frame's faces by IoU and assign IDs. Box EMA is also applied here."""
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
