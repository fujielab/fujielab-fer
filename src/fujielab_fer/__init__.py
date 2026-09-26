"""fujielab-fer: 顔表情認識モジュール（py-feat Detectorv2 multitask v28 を軸にした高速版）。

    from fujielab_fer import FaceExpressionRecognizer
    fer = FaceExpressionRecognizer()
    faces = fer(frame_bgr)            # list[FaceResult]
"""

__version__ = "0.1.0"

from .engine import AU_NAMES, BLENDSHAPE_NAMES, EMOTION_NAMES, MultitaskEngine, RawOutput
from .recognizer import FaceExpressionRecognizer, FaceResult

__all__ = ["AU_NAMES", "BLENDSHAPE_NAMES", "EMOTION_NAMES", "FaceExpressionRecognizer", "FaceResult", "MultitaskEngine",
           "RawOutput"]
