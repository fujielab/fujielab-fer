"""予測したメッシュの外接矩形 → SCRFD の枠、の変換の係数を推定する（recognizer.MESH_TO_BOX）。

    uv run python tools/fit_mesh_to_box.py

fujielab-db のベンチマークの RAF-DB の SCRFD の枠で切り出して推論し、メッシュ（フレームの座標）の外接矩形と
SCRFD の枠の関係（中心のずれ ÷ 一辺・幅と高さの比）の中央値をとる。追跡では、この変換で作った枠で次のフレームを
切り出すので、変換した枠で推論し直した出力と、元の SCRFD の枠での出力の差も出す。
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fujielab_fer import recognizer as R
from fujielab_fer.crop import crop_chips
from fujielab_fer.engine import MultitaskEngine

BENCH = Path("/autofs/diamond5/share/users/fujie/work/fujielab-db/benchmark/facial_expression")
RAF_IMG = Path("/autofs/diamond2/share/corpus/RAF/extracted/basic/Image/original")


def main(n=400):
    eng = MultitaskEngine(device="cuda", compile=False)
    bx = np.load(BENCH / ".cache/boxes/raf.npz")
    idx = np.linspace(0, len(bx["keys"]) - 1, n).astype(int)
    frames = [cv2.imread(str(RAF_IMG / f"{bx['keys'][i]}.jpg")) for i in idx]
    boxes = bx["box"][idx]
    faces = []
    for fr, b in zip(frames, boxes):
        chips, reg = crop_chips(fr, [b])
        faces += R.decode(eng.run(chips), [b], None, reg)
    st = []
    for f, b in zip(faces, boxes):
        m = f.mesh
        x0, y0, x1, y1 = m[:, 0].min(), m[:, 1].min(), m[:, 0].max(), m[:, 1].max()
        w, h = x1 - x0, y1 - y0
        s = max(w, h)
        st.append([((b[0] + b[2]) / 2 - (x0 + x1) / 2) / s, ((b[1] + b[3]) / 2 - (y0 + y1) / 2) / s,
                   (b[2] - b[0]) / w, (b[3] - b[1]) / h])
    st = np.array(st)
    med = np.median(st, 0)
    print("dcx, dcy, sw, sh の中央値:", np.round(med, 4), " IQR:", np.round(np.percentile(st, 75, 0)
                                                                      - np.percentile(st, 25, 0), 4))
    R.MESH_TO_BOX.update(dcx=float(med[0]), dcy=float(med[1]), sw=float(med[2]), sh=float(med[3]))
    ious, demo, dau = [], [], []
    for fr, b, f in zip(frames, boxes, faces):
        nb = R.mesh_to_box(f.mesh)
        ious.append(R._iou(b, nb))
        chips, reg = crop_chips(fr, [nb])
        g = R.decode(eng.run(chips), [nb], None, reg)[0]
        demo.append(np.abs(g.emotion_probs - f.emotion_probs).max())
        dau.append(np.abs(g.au_probs - f.au_probs).mean())
    print(f"変換した枠と SCRFD の枠の IoU: median {np.median(ious):.3f}, 5%点 {np.percentile(ious, 5):.3f}")
    print(f"変換した枠で推論し直したときの差: 表情の確率の最大差 median {np.median(demo):.4f}、"
          f"AU の平均差 median {np.median(dau):.4f}")


if __name__ == "__main__":
    main()
