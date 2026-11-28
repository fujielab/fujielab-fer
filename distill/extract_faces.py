"""Distillation training data: detect faces in corpus images/videos and store 256x256 chips, cropped the same way as
py-feat, as JPEG.

    python distill/extract_faces.py --out /home/fujie/data/fer_distill --workers 6 --gpus 0,1

No labels are used (teacher = py-feat v28 outputs, computed on the fly during training). Corpora used for evaluation
(AffectNet val, RAF-DB test, DISFA, EmotioNet, CK+, JAFFE, AIST, FER2013, ExpW) are not used.

Output: ``<out>/<source>/w<k>.bin`` (concatenated JPEGs) and ``w<k>.idx.jsonl`` (one line per face: offset,
length, source location, box, etc.). Finished items are written to ``w<k>.done``, so a stopped run can resume.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

C2 = Path("/autofs/diamond2/share/corpus")


def build_items() -> list[dict]:
    """List of (source, path, kind, sampling)."""
    items = []

    def add(source, paths, kind, **kw):
        for p in sorted(paths):
            items.append({"source": source, "path": str(p), "kind": kind, **kw})

    add("affectnet_train", glob.glob(str(C2 / "AffectNet/train_set/images/*.jpg")), "image", max_faces=1)
    add("raf_train", [p for p in glob.glob(str(C2 / "RAF/extracted/basic/Image/original/train_*.jpg"))], "image",
        max_faces=1)
    # long videos: keyframes only (MOSEI has about 1 per 8 s -> all; Hazumi about 1 per s -> every other one)
    add("mosei", glob.glob(str(C2 / "CMU-MOSEI/Raw/Videos/Full/Combined/*.mp4")), "video", stride=1, max_frames=120,
        max_faces=2)
    add("hazumi", glob.glob(str(C2 / "Hazumi/extracted/Hazumi*_video/**/*.mp4"), recursive=True), "video",
        stride=2, max_frames=900, max_faces=2)
    meld = []
    for d in ("train_splits", "dev_splits_complete", "output_repeated_splits_test"):
        meld += glob.glob(str(C2 / "MELD/MELD.Raw" / d / "*.mp4"))
    add("meld", meld, "clip", n_frames=3, max_faces=4)
    add("cremad", glob.glob(str(C2 / "CREMA-D/VideoFlash/*.flv")), "clip", n_frames=3, max_faces=1)
    # RAVDESS: 01 = video + audio, 02 = video only (same video) -> 02 only
    add("ravdess", glob.glob(str(C2 / "RAVDESS/Video_*_Actor_*/Actor_*/02-*.mp4")), "clip", n_frames=4, max_faces=1)
    return items


def item_key(it) -> str:
    return it["source"] + ":" + it["path"]


def _keyframes(path: str, stride: int, max_frames: int):
    """Decode only keyframes (I-frames) with ffmpeg (orders of magnitude faster than decoding all frames)."""
    import subprocess

    import cv2
    import numpy as np

    cap = cv2.VideoCapture(path)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if w <= 0 or h <= 0:
        return
    cmd = ["ffmpeg", "-v", "error", "-threads", "1", "-skip_frame", "nokey", "-i", path, "-an", "-fps_mode",
           "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-threads", "1", "pipe:1"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n, k, size = 0, 0, w * h * 3
    try:
        while n < max_frames:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            if k % stride == 0:
                yield k, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                n += 1
            k += 1
    finally:
        p.kill()
        p.wait()


def frames_of(it):
    """Yield (frame index, BGR image) in order (keyframe indices for video)."""
    import cv2

    if it["kind"] == "image":
        im = cv2.imread(it["path"], cv2.IMREAD_COLOR)
        if im is not None:
            yield 0, im
        return
    if it["kind"] == "video":
        yield from _keyframes(it["path"], it.get("stride", 1), it["max_frames"])
        return
    # short clips: decode from the start and take n_frames evenly spaced frames (one decoding thread)
    cap = cv2.VideoCapture(it["path"], cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = sorted({int(n * (k + 1) / (it["n_frames"] + 1)) for k in range(it["n_frames"])}) if n > 0 else []
    want_set, last = set(want), (want[-1] if want else -1)
    i = 0
    while i <= last:
        if not cap.grab():                # grab only decodes (no color conversion)
            break
        if i in want_set:
            ok, im = cap.retrieve()
            if ok:
                yield i, im
        i += 1
    cap.release()


def worker(rank: int, nworkers: int, gpu: str, out: Path, items: list[dict], min_side: int, min_score: float):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import torch  # noqa: F401  (load torch's CUDA libraries before onnxruntime)

    from fujielab_fer.crop import crop_chip
    from fujielab_fer.detector import SCRFD

    # two workers with the same rank would append to the same file and corrupt the index offsets; prevent with an
    # exclusive lock
    import fcntl

    lock = open(out / f".lock_w{rank}", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError(f"worker {rank} is already run by another process ({out})") from None
    det = SCRFD(device="cuda", det_size=640, thresh=min_score, backend="cuda")
    mine = [it for it in items if int(hashlib.md5(item_key(it).encode()).hexdigest(), 16) % nworkers == rank]
    files = {}
    t0, nf = time.time(), 0
    for n_done, it in enumerate(mine):
        src = it["source"]
        if src not in files:
            d = out / src
            d.mkdir(parents=True, exist_ok=True)
            done_p = d / f"w{rank}.done"
            done = set(done_p.read_text().splitlines()) if done_p.exists() else set()
            binf = open(d / f"w{rank}.bin", "ab")
            files[src] = (binf, open(d / f"w{rank}.idx.jsonl", "a"), open(done_p, "a"), done)
        binf, idxf, donef, done = files[src]
        if it["path"] in done:
            continue
        recs = []
        for fno, img in frames_of(it):
            h, w = img.shape[:2]
            if it["kind"] == "image" and max(h, w) < 1000:
                # small pre-cropped images are padded with gray before detection (same as the fujielab-db benchmark)
                pad = int(0.5 * max(h, w))
                big = np.full((h + 2 * pad, w + 2 * pad, 3), 127, np.uint8)
                big[pad:pad + h, pad:pad + w] = img
                boxes, scores, _ = det.detect(big)
                boxes = boxes - pad
            else:
                boxes, scores, _ = det.detect(img)
            keep = [(b, s) for b, s in zip(boxes, scores)
                    if s >= min_score and min(b[2] - b[0], b[3] - b[1]) >= min_side]
            keep.sort(key=lambda bs: -(bs[0][2] - bs[0][0]) * (bs[0][3] - bs[0][1]))
            for b, s in keep[:it["max_faces"]]:
                chip, _ = crop_chip(img, b)
                ok, jpg = cv2.imencode(".jpg", chip, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not ok:
                    continue
                off = binf.tell()
                binf.write(jpg.tobytes())
                recs.append({"off": off, "len": len(jpg), "path": it["path"], "frame": fno, "w": w, "h": h,
                             "box": [round(float(v), 1) for v in b], "score": round(float(s), 3)})
        binf.flush()
        for r in recs:
            idxf.write(json.dumps(r) + "\n")
        idxf.flush()
        donef.write(it["path"] + "\n")
        donef.flush()
        nf += len(recs)
        if n_done % 200 == 0:
            el = time.time() - t0
            print(f"[w{rank}] {n_done}/{len(mine)} items, faces {nf}, {el / 60:.1f} min", flush=True)
    for binf, idxf, donef, _ in files.values():
        binf.close()
        idxf.close()
        donef.close()
    print(f"[w{rank}] done: faces {nf}, {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--sources", default=None, help="comma-separated (default: all)")
    ap.add_argument("--min-side", type=int, default=40, help="minimum short side of the box (pixels)")
    ap.add_argument("--min-score", type=float, default=0.6)
    ap.add_argument("--list", action="store_true", help="only print the number of items")
    ap.add_argument("--pidfile", default=None, help="write own pid (if launched with setsid, kill -- -<pid> stops everything)")
    a = ap.parse_args()

    if a.pidfile:
        Path(a.pidfile).write_text(str(os.getpid()))
    items = build_items()
    if a.sources:
        items = [it for it in items if it["source"] in a.sources.split(",")]
    from collections import Counter

    print("number of items:", dict(Counter(it["source"] for it in items)), flush=True)
    if a.list:
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import multiprocessing as mp

    gpus = a.gpus.split(",")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=worker, args=(r, a.workers, gpus[r % len(gpus)], out, items, a.min_side, a.min_score))
          for r in range(a.workers)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()


if __name__ == "__main__":
    main()
