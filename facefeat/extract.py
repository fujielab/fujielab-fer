"""Video -> 25 Hz face-feature time series (one file per video). Multiple machines/GPUs compete for items from the
same list.

    python facefeat/extract.py manifest --sources mhhs,noxi,hazumi,seamless --seamless-max-sec 360 \\
        --out /autofs/diamond5/share/users/fujie/work/fujielab-fer-data/seqfeat
    python facefeat/extract.py run --out <...>/seqfeat --gpu 0            # one per machine and GPU

Processing: decode the video on the GPU (NVDEC, torchcodec) and, on a 25 Hz grid (the frame nearest to t = k/25),
1. detect faces with SCRFD once every 4 frames (every 160 ms) (matched to the previous face by IoU, else the largest
   face), and linearly interpolate the box in between (offline, so future detections are used too)
2. crop the same way as py-feat (GPU grid_sample) -> run both the teacher (py-feat v28) and nano models
3. save the outputs (AU, expression logits, VA, pose, gaze, blendshapes, 68 landmarks) and the head-input vectors
   (c5, gX, eye)

Output ``<out>/<key>.npz`` (float16):
  t [T] seconds, valid [T], box [T,4], score [T] (NaN for interpolated frames), region [T,3] (crop origin and side)
  for each model m in {t, n} (teacher, nano): m_au [T,20], m_emo [T,7] (logits), m_va [T,2], m_pose [T,6],
  m_gaze [T,2], m_bs [T,52], m_lmk [T,68,2] (0-1 on the chip), m_c5 [T,768|640], m_gx [T,512], m_eye [T,512]
  meta (JSON string): original fps, frame count, duration, corpus, speaker, crop region, etc.
Invalid frames (no face) are 0.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import socket
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "facefeat"))

RATE = 25.0
# None = py-feat v28 (teacher, from public HF). nano loads the same weights as the private HF repo
# fujielab/fujielab-fer-nano from shared storage (so other machines do not need an HF token)
MODELS = {"t": None, "n": os.environ.get(
    "FACEFEAT_NANO", "/autofs/diamond5/share/users/fujie/work/fujielab-fer-data/students/nano_t512_ep12.safetensors")}


# ============================================================ manifest
def cmd_manifest(a):
    import corpora

    items = corpora.build(a.sources.split(","), seamless_max_sec=a.seamless_max_sec)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "manifest.jsonl"
    with open(p, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{p}: {len(items)} videos")


# ============================================================ claiming (exclusive create on NFS)
def claim(out: Path, key: str, stale_h: float = 6.0) -> bool:
    done, lock = out / f"{key}.npz", out / f"{key}.lock"
    if done.exists():
        return False
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            if time.time() - lock.stat().st_mtime < stale_h * 3600:
                return False
            lock.unlink()            # re-take stale locks (left by crashed processes)
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, FileNotFoundError):
            return False
    os.write(fd, f"{socket.gethostname()} {os.getpid()} {time.time()}\n".encode())
    os.close(fd)
    return True


# ============================================================ extraction
class Extractor:
    def __init__(self, device="cuda", batch=64, det_every=4, det_size=640, compile=True):
        import torch

        from fujielab_fer.detector import SCRFD
        from fujielab_fer.engine import load_model, resolve_weights

        self.torch = torch
        self.dev = torch.device(device)
        cap = torch.cuda.get_device_capability(self.dev)
        self.amp = torch.bfloat16 if cap[0] >= 8 else torch.float16    # fp16 on Turing (2080 Ti)
        self.batch, self.det_every, self.det_size = batch, det_every, det_size
        self.det = SCRFD(device=device, det_size=det_size, thresh=0.5)
        self.models = {}
        for k, w in MODELS.items():
            m = load_model(resolve_weights(w)).to(self.dev).eval().to(memory_format=torch.channels_last)
            fwd = torch.compile(m, dynamic=False) if compile else m
            self.models[k] = (m, fwd)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1) * 255
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1) * 255
        from fujielab_fer._pyfeat_v2 import DLIB68_FROM_MP478

        self.idx68 = torch.tensor(DLIB68_FROM_MP478, device=self.dev)

    # ---------------- detection (once every 3 frames, downscaled on the GPU, then SCRFD on the CPU)
    def _detect(self, frames):
        """frames [B,3,H,W] uint8 RGB (GPU) -> (boxes [M,4], scores [M]) for each frame."""
        torch, F = self.torch, self.torch.nn.functional
        B, _, H, W = frames.shape
        s = min(1.0, self.det_size / max(H, W))
        if s < 1.0:   # downscale 16 frames at a time (converting all to float at once eats memory)
            small = torch.cat([F.interpolate(frames[j:j + 16].float(), scale_factor=s, mode="bilinear", antialias=True,
                                             align_corners=False).round_().clamp_(0, 255).to(torch.uint8)
                               for j in range(0, B, 16)])
        else:
            small = frames
        small = small.flip(1).permute(0, 2, 3, 1).contiguous().cpu().numpy()   # BGR HWC
        out = []
        for im in small:
            b, sc, _ = self.det.detect(im)
            out.append((b / s, sc))
        return out

    @staticmethod
    def _iou(a, b):
        ix = np.maximum(0, np.minimum(a[:, 2], b[2]) - np.maximum(a[:, 0], b[0]))
        iy = np.maximum(0, np.minimum(a[:, 3], b[3]) - np.maximum(a[:, 1], b[1]))
        inter = ix * iy
        return inter / ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6)

    def _choose(self, dets, prev):
        b, sc = dets
        if len(b) == 0:
            return None, np.nan
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        if prev is not None:
            iou = self._iou(b, prev)
            if iou.max() > 0.3:
                i = int(iou.argmax())
                return b[i], sc[i]
        i = int(area.argmax())
        return b[i], sc[i]

    # ---------------- models
    def _run_models(self, chips, out, sel):
        """chips [N,3,256,256] float RGB 0-255 -> write each model's outputs to out[m_*][sel]."""
        torch, F = self.torch, self.torch.nn.functional
        N = chips.shape[0]
        for k, (m, fwd) in self.models.items():
            size = m.cfg["image_size"]
            for s in range(0, N, self.batch):
                c = chips[s:s + self.batch]
                n = c.shape[0]
                if n < self.batch:                     # pad with zeros to keep the compiled shape fixed
                    c = torch.cat([c, c.new_zeros((self.batch - n, *c.shape[1:]))])
                x = F.interpolate(c, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
                x = ((x - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
                with torch.no_grad(), torch.autocast("cuda", dtype=self.amp):
                    o = fwd(x, return_feats=True)
                idx = sel[s:s + n]
                put = {"au": o["au"], "emo": o["emotion_logits"], "va": o["va"], "pose": o["pose"], "gaze": o["gaze"],
                       "bs": o["blendshapes"], "lmk": o["mesh"][:, self.idx68, :2], "c5": o["feat_c5"],
                       "gx": o["feat_gx"], "eye": o["feat_eye"]}
                for name, v in put.items():
                    arr = out.setdefault(f"{k}_{name}", None)
                    v = v[:n].float().cpu().numpy().astype(np.float16)
                    if arr is None:
                        arr = out[f"{k}_{name}"] = np.zeros((out["T"], *v.shape[1:]), np.float16)
                    arr[idx] = v

    # ---------------- one video
    def process(self, it: dict, chunk: int = 240, max_side: int = 1280, force_ffmpeg: bool = False) -> dict:
        """One video -> features. ``max_side``: videos whose long side exceeds this (Seamless's 1080x1920, 4K, etc.) are
        downscaled first (antialiased; faces remain large enough for a 256 chip). Saves memory and crop/detection
        work."""
        torch = self.torch
        from fujielab_fer.crop import crop_chips_torch

        src = FrameSource(it["path"], it.get("crop"), max_side, str(self.dev), force_ffmpeg)
        T, scale, fps, nfr, dur = src.T, src.scale, src.fps, src.nfr, src.dur
        H, W = src.read_hw                                      # frames per read set by the decoded size
        chunk = max(self.det_every * 6, min(chunk, int(chunk * (1280 * 720) / (H * W))))
        chunk -= chunk % self.det_every                         # so that the frame after a chunk is a detection frame
        out = {"T": T}
        valid = np.zeros(T, bool)
        box = np.zeros((T, 4), np.float32)
        score = np.full(T, np.nan, np.float32)
        region = np.zeros((T, 3), np.float32)
        prev, last_det = None, None                             # last_det = (index, box or None, score)
        s = 0
        while s < T:
            e = min(T, s + chunk)
            fr = src.read(s, e + 1 if e < T else e)                # also read next chunk's first (detection) frame
            if fr.shape[0] < (e + 1 if e < T else e) - s:         # video was shorter (fps rounding, etc.)
                T = s + fr.shape[0]
                e = min(e, T)
                if e <= s:
                    break
            n_read = fr.shape[0]
            det_idx = [i for i in range(s, s + n_read) if i % self.det_every == 0 or i == T - 1]
            dets = self._detect(fr[[i - s for i in det_idx]]) if det_idx else []
            dbox = {}
            if last_det is not None and last_det[0] < s:          # previous chunk's last detection (interp. left end)
                dbox[last_det[0]] = (last_det[1], last_det[2])
            for i, dd in zip(det_idx, dets):
                b, sc = self._choose(dd, prev)
                dbox[i] = (b, sc)
                if b is not None:
                    prev = b
            keys = sorted(dbox)
            for i in range(s, e):
                if i in dbox:
                    b, sc = dbox[i]
                    if b is not None:
                        valid[i], box[i], score[i] = True, b, sc
                    continue
                lo = max((d for d in keys if d <= i), default=None)
                hi = min((d for d in keys if d >= i), default=None)
                if lo is None or hi is None or dbox[lo][0] is None or dbox[hi][0] is None or hi - lo > 2 * self.det_every:
                    continue
                w = (i - lo) / (hi - lo)
                valid[i], box[i] = True, (1 - w) * dbox[lo][0] + w * dbox[hi][0]
            done_det = [d for d in keys if d < e]
            if done_det:
                d = max(done_det)
                last_det = (d, dbox[d][0], dbox[d][1])
            if e in dbox:                                         # detection after the chunk is reused next chunk
                last_det = (e, dbox[e][0], dbox[e][1])
                # to avoid detecting again in the next chunk, advance prev instead of storing the detection in src
            sel = np.array([i for i in range(s, e) if valid[i]], np.int64)
            if len(sel):
                parts = [crop_chips_torch(fr, torch.from_numpy(box[sel[j:j + 32]]),
                                          frame_idx=torch.from_numpy(sel[j:j + 32] - s))
                         for j in range(0, len(sel), 32)]
                chips = torch.cat([p[0] for p in parts])
                region[sel] = torch.cat([p[1] for p in parts]).cpu().numpy()
                self._run_models(chips, out, sel)
            s = e
        src.close()
        if not valid.any():
            raise RuntimeError("no face found in any frame")
        T = min(T, out["T"])
        out = {k: (v[:T] if isinstance(v, np.ndarray) else v) for k, v in out.items() if k != "T"}
        # missing model outputs (all frames invalid) are filled with zeros
        # map coordinates back to original video pixels (within the cropped region) (horizontally also undo sar for the
        # display aspect)
        ux, uy = scale * src.sar, scale
        unbox = np.array([ux, uy, ux, uy], np.float32)
        unreg = np.array([ux, uy, uy], np.float32)              # side length in vertical pixels
        valid, box, score, region = valid[:T], box[:T] / unbox, score[:T], region[:T] / unreg
        meta = {"fps": fps, "num_frames": nfr, "duration": dur, "rate": RATE, "corpus": it["corpus"],
                "speaker": it["speaker"], "group": it["group"], "path": it["path"], "crop": it.get("crop"),
                "lang": it.get("lang"), "models": {"t": "py-feat/face_multitask_v2@v28", "n": "fujielab/fujielab-fer-nano"},
                "det_every": self.det_every, "scale": scale, "sar": src.sar, "decoder": src.kind, "host": socket.gethostname()}
        return {"t": (np.arange(T) / RATE).astype(np.float32), "valid": valid, "box": box, "score": score,
                "region": region, **out, "meta": np.array(json.dumps(meta, ensure_ascii=False))}


class FrameSource:
    """Return frames on the 25 Hz grid for ranges [i0, i1) (monotonically advancing) as GPU uint8 RGB ``[n,3,H,W]``.

    - 8-bit videos: decode with torchcodec on the GPU (NVDEC) and take the frame nearest to t = k/25
    - 10-bit videos (e.g. Seamless's H.264 High 10; NVDEC cannot decode 10-bit H.264): let ffmpeg (multithreaded,
      CPU) do the region crop, decimation to 25 Hz and downscaling, then send RGB to the GPU
    Both: ``crop`` (region) -> downscale (antialiased) if the long side exceeds ``max_side``. Coordinates are after
    downscaling (``scale`` times). Videos with non-square pixels (Seamless V01: 2160x2160 pixels displayed at 9:16)
    are converted to the display shape (width times ``sar``).
    """

    def __init__(self, path, crop, max_side, device, force_ffmpeg=False):
        import subprocess

        import torch

        self.torch, self.device, self.path, self.crop = torch, device, path, crop
        pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                             "stream=width,height,pix_fmt,codec_name,nb_frames,r_frame_rate,avg_frame_rate,"
                             "sample_aspect_ratio:format=duration",
                             "-of", "json", path], capture_output=True, text=True, timeout=120)
        info = json.loads(pr.stdout)
        st = info["streams"][0]
        num, den = (st.get("avg_frame_rate") or st["r_frame_rate"]).split("/")
        self.fps = float(num) / float(den) if float(den) else 25.0
        self.dur = float(info["format"]["duration"])
        self.nfr = int(st.get("nb_frames") or round(self.dur * self.fps))
        w, h = int(st["width"]), int(st["height"])
        self.read_hw = (h, w)                                   # NVDEC decodes at original size (before crop)
        if crop:
            w, h = crop[2] - crop[0], crop[3] - crop[1]
        sn, _, sd = (st.get("sample_aspect_ratio") or "1:1").partition(":")
        self.sar = float(sn) / float(sd) if sd and float(sn) > 0 and float(sd) > 0 else 1.0
        wd = w * self.sar                                       # display width
        self.scale = min(1.0, max_side / max(h, wd))
        self.out_hw = (int(round(h * self.scale)) // 2 * 2, int(round(wd * self.scale)) // 2 * 2)
        self.resize = self.scale < 1.0 or abs(self.sar - 1.0) > 1e-3
        self.T = int(np.floor(min(self.dur, self.nfr / self.fps) * RATE))
        ten_bit = "10" in st.get("pix_fmt", "") or "12" in st.get("pix_fmt", "")
        self.kind = "ffmpeg" if force_ffmpeg or ten_bit or st.get("codec_name") not in ("h264", "hevc") else "nvdec"
        self.pos = 0
        if self.kind == "nvdec":
            from torchcodec.decoders import VideoDecoder

            self.dec = VideoDecoder(path, device=device)
            self.nfr = int(self.dec.metadata.num_frames or self.nfr)
        else:
            H, W = self.out_hw
            vf = []
            if crop:
                vf.append(f"crop={crop[2] - crop[0]}:{crop[3] - crop[1]}:{crop[0]}:{crop[1]}")
            vf.append(f"fps={RATE:g}")
            if self.resize or crop:
                vf.append(f"scale={W}:{H}:flags=area")
            self.proc = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "0", "-filter_threads", "4", "-i", path,
                                          "-an", "-vf", ",".join(vf), "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=1 << 24)
            self.frame_bytes = H * W * 3
            self.read_hw = self.out_hw
            self.carry = None                                   # last frame of the previous read (overlap)

    def read(self, i0, i1):
        torch = self.torch
        F = torch.nn.functional
        if self.kind == "nvdec":
            idx = [min(int(round(k / RATE * self.fps)), self.nfr - 1) for k in range(i0, i1)]
            fr = self.dec.get_frames_at(idx).data
            if self.crop:
                x0, y0, x1, y1 = self.crop
                fr = fr[:, :, y0:y1, x0:x1]
            if self.resize:
                H, W = self.out_hw
                fr = torch.cat([F.interpolate(fr[j:j + 32].float(), size=(H, W), mode="bilinear", antialias=True,
                                              align_corners=False).round_().clamp_(0, 255).to(torch.uint8)
                                for j in range(0, fr.shape[0], 32)])
            return fr
        H, W = self.out_hw
        frames = []
        k = i0
        if self.carry is not None and self.carry[0] == i0:     # starts at the last frame of the previous chunk
            frames.append(self.carry[1])
            k += 1
        need = i1 - k
        if need > 0:
            buf = self.proc.stdout.read(self.frame_bytes * need)
            n = len(buf) // self.frame_bytes
            if n:
                arr = np.frombuffer(buf[:n * self.frame_bytes], np.uint8).reshape(n, H, W, 3)
                frames.append(torch.from_numpy(arr.copy()).to(self.device).permute(0, 3, 1, 2))
        fr = torch.cat(frames) if frames else torch.zeros((0, 3, H, W), dtype=torch.uint8, device=self.device)
        if fr.shape[0]:
            self.carry = (i0 + fr.shape[0] - 1, fr[-1:])
        return fr.contiguous()

    def close(self):
        if self.kind == "ffmpeg":
            self.proc.kill()
            self.proc.wait()


def cmd_run(a):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", a.gpu)
    # resolution differs per video, so the cache fragments and grows (runs out with several processes on one GPU)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    if a.mem_frac:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)

    out = Path(a.out)
    items = [json.loads(line) for line in open(out / "manifest.jsonl")]
    if a.corpora:
        items = [it for it in items if it["corpus"] in a.corpora.split(",")]
    random.Random(f"{socket.gethostname()}:{a.gpu}").shuffle(items) if a.shuffle else None
    ex = Extractor(batch=a.batch, det_every=a.det_every, compile=not a.no_compile)
    log = open(out / f"log_{socket.gethostname()}_gpu{a.gpu}.txt", "a")
    n_done = n_frames = 0
    t0 = time.time()
    for it in items:
        key = it["key"]
        if not claim(out, key):
            continue
        lock = out / f"{key}.lock"
        try:
            t1 = time.time()
            try:
                res = ex.process(it)
            except RuntimeError as e:          # NVDEC-unreadable videos (some NoXi etc.): ffmpeg (CPU)
                if "torchcodec" not in str(e) and "Cuda" not in str(e) and "NVDEC" not in str(e):
                    raise
                torch.cuda.empty_cache()
                res = ex.process(it, force_ffmpeg=True)
            tmp = out / f"{key}.tmp.npz"
            np.savez(tmp, **res)
            os.replace(tmp, out / f"{key}.npz")
            T, v = len(res["t"]), int(res["valid"].sum())
            n_done += 1
            n_frames += T
            msg = (f"{time.strftime('%H:%M:%S')} {key} T={T} valid={v / max(T, 1):.2f} "
                   f"{T / (time.time() - t1):.0f} fr/s (total {n_done} files, "
                   f"{n_frames / (time.time() - t0):.0f} fr/s)")
        except Exception as e:      # log broken videos etc. and move on
            msg = f"{time.strftime('%H:%M:%S')} {key} ERROR {type(e).__name__}: {e}"
            (out / f"{key}.err").write_text(msg + "\n")
            torch.cuda.empty_cache()
        finally:
            lock.unlink(missing_ok=True)
            torch.cuda.empty_cache()
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()
        if a.max_items and n_done >= a.max_items:
            break


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--sources", default="mhhs,noxi,hazumi,seamless")
    m.add_argument("--seamless-max-sec", type=float, default=360)
    m.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--gpu", default="0")
    r.add_argument("--corpora", default=None)
    r.add_argument("--batch", type=int, default=64)
    r.add_argument("--det-every", type=int, default=4)
    r.add_argument("--no-compile", action="store_true")
    r.add_argument("--shuffle", action="store_true",
                   help="shuffle the order per machine (less contention for the same video)")
    r.add_argument("--max-items", type=int, default=0)
    r.add_argument("--mem-frac", type=float, default=0.0,
                   help="upper limit of the GPU memory fraction for this process (when several share one GPU)")
    a = ap.parse_args()
    {"manifest": cmd_manifest, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
