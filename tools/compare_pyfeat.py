"""py-feat 本体（MultitaskModel ＋ extract_face_square_pad_torch）と fujielab_fer の出力を、実画像で比べる。

    uv run python tools/compare_pyfeat.py --n 64

fujielab-db のベンチマーク（benchmark/facial_expression）の顔の枠のキャッシュ（SCRFD）と RAF-DB の画像を使う。
(a) 同じチップ（py-feat の切り出し）でのモデルの差、(b) 切り出し（cv2）まで含めた差、を出す。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fujielab_fer.crop import crop_chips
from fujielab_fer.engine import MultitaskEngine, resolve_weights

BENCH = Path("/autofs/diamond5/share/users/fujie/work/fujielab-db/benchmark/facial_expression")
RAF_IMG = Path("/autofs/diamond2/share/corpus/RAF/extracted/basic/Image/original")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from feat.multitask.inference import MultitaskModel
    from feat.utils.image_operations import extract_face_square_pad_torch

    bx = np.load(BENCH / ".cache/boxes/raf.npz")
    idx = np.linspace(0, len(bx["keys"]) - 1, a.n).astype(int)
    frames = [cv2.imread(str(RAF_IMG / f"{bx['keys'][i]}.jpg")) for i in idx]
    boxes = bx["box"][idx]

    w = resolve_weights()
    ref = MultitaskModel(device=a.device, weights_path=w)
    ref32 = MultitaskModel(device=a.device, weights_path=w, amp=False)
    eng = MultitaskEngine(w, device=a.device)
    eng_eager = MultitaskEngine(w, device=a.device, cuda_graph=False)

    # py-feat の切り出し（float の 0〜1 の RGB）
    pf_chips = []
    for fr, b in zip(frames, boxes):
        t = torch.from_numpy(np.ascontiguousarray(fr[:, :, ::-1])).permute(2, 0, 1)[None].to(a.device).float() / 255
        c, _ = extract_face_square_pad_torch(t, torch.tensor([b], device=a.device, dtype=torch.float32), face_size=256,
                                             expand_bbox=1.2, frame_idx=torch.zeros(1, dtype=torch.long,
                                                                                    device=a.device))
        pf_chips.append(c)
    pf_chips = torch.cat(pf_chips)
    # 同じチップを uint8 の BGR に（py-feat のチップを丸めたもの）
    same_u8 = (pf_chips * 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).flip(-1).cpu().numpy()
    my_chips = np.concatenate([crop_chips(fr, [b])[0] for fr, b in zip(frames, boxes)])
    print(f"chip の差（cv2 vs py-feat、0〜255）: mean {np.abs(my_chips.astype(float) - same_u8).mean():.3f}, "
          f"max {np.abs(my_chips.astype(float) - same_u8).max():.0f}")

    def pf(model, chips):
        outs = [model(chips[i:i + 8]) for i in range(0, len(chips), 8)]
        cat = lambda k: np.concatenate([getattr(o, k) for o in outs])
        return {"au": cat("au"), "emotion": cat("emotion"), "va": np.stack([cat("valence"), cat("arousal")], 1),
                "pose": cat("pose"), "gaze": cat("gaze"), "blendshapes": cat("blendshapes"), "mesh": cat("mesh478")}

    R = pf(ref, pf_chips)
    R32 = pf(ref32, pf_chips)
    variants = {
        "py-feat fp32（参考: bf16 の揺れの大きさ）": R32,
        "engine graph, same chip": vars(eng.run(same_u8)),
        "engine eager, same chip": vars(eng_eager.run(same_u8)),
        "engine graph, cv2 chip": vars(eng.run(my_chips)),
    }
    print(f"\n基準: py-feat MultitaskModel（bf16）, {a.n} 顔。値は |差| の平均 / 最大")
    keys = ["au", "emotion", "va", "pose", "gaze", "blendshapes", "mesh"]
    print(f"{'':42s}" + "".join(f"{k:>18s}" for k in keys) + f"{'argmax一致':>12s}")
    for name, V in variants.items():
        row = ""
        for k in keys:
            d = np.abs(np.asarray(V[k], float) - np.asarray(R[k], float))
            row += f"{d.mean():9.4f}/{d.max():7.4f} "
        agree = (V["emotion"].argmax(1) == R["emotion"].argmax(1)).mean()
        print(f"{name:42s}{row}{agree:10.3f}")


if __name__ == "__main__":
    main()
