"""Equivalence with py-feat itself (py-feat is a dev dependency). Weights are fetched from HF (or
FUJIELAB_FER_WEIGHTS).

    uv run pytest -q
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

feat = pytest.importorskip("feat")

from fujielab_fer.crop import crop_chips
from fujielab_fer.engine import MultitaskEngine, resolve_weights

CUDA = torch.cuda.is_available()


def _frames(n=6, seed=0):
    """Not a face, but a smooth-pattern image (enough for checking the model's numerics)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        small = rng.integers(0, 255, (12, 16, 3), dtype=np.uint8)
        import cv2

        out.append(cv2.resize(small, (640, 480), interpolation=cv2.INTER_CUBIC))
    return out


BOXES = [[200, 120, 380, 360], [-40, 300, 150, 520], [500, 10, 700, 200], [100, 100, 140, 150],
         [0, 0, 640, 480], [300, 200, 330, 260]]   # includes boxes extending outside the frame


def _pyfeat_chips(frames, boxes, device):
    from feat.utils.image_operations import extract_face_square_pad_torch

    out = []
    for fr, b in zip(frames, boxes):
        t = torch.from_numpy(np.ascontiguousarray(fr[:, :, ::-1])).permute(2, 0, 1)[None].to(device).float() / 255
        c, _ = extract_face_square_pad_torch(t, torch.tensor([b], dtype=torch.float32, device=device), face_size=256,
                                             expand_bbox=1.2, frame_idx=torch.zeros(1, dtype=torch.long,
                                                                                    device=device))
        out.append(c)
    return torch.cat(out)


def test_crop_matches_pyfeat():
    frames = _frames()
    ref = _pyfeat_chips(frames, BOXES, "cpu")
    ref = (ref * 255).permute(0, 2, 3, 1).flip(-1).numpy()
    mine = np.concatenate([crop_chips(fr, [b])[0] for fr, b in zip(frames, BOXES)]).astype(np.float64)
    d = np.abs(mine - ref)
    assert d.mean() < 0.6 and d.max() <= 2.0, (d.mean(), d.max())


@pytest.fixture(scope="module")
def weights():
    return resolve_weights()


@pytest.mark.skipif(not CUDA, reason="no CUDA")
def test_engine_matches_pyfeat(weights):
    from feat.multitask.inference import MultitaskModel

    frames = _frames()
    chips = _pyfeat_chips(frames, BOXES, "cuda")
    ref = MultitaskModel(device="cuda", weights_path=weights)(chips)
    u8 = (chips * 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).flip(-1).cpu().numpy()
    eng = MultitaskEngine(weights, device="cuda", compile=False)
    o = eng.run(u8)
    # within bf16 rounding jitter (about the same as py-feat's own bf16 vs fp32 difference)
    assert np.abs(o.emotion - ref.emotion).max() < 0.05
    assert np.abs(o.va[:, 0] - ref.valence).max() < 0.05
    assert np.abs(o.au - ref.au).mean() < 0.01
    assert np.abs(o.mesh - ref.mesh478).max() < 0.02
    assert np.abs(o.blendshapes - ref.blendshapes).mean() < 0.01
    assert np.abs(o.gaze - ref.gaze).mean() < 0.02


@pytest.mark.skipif(not CUDA, reason="no CUDA")
def test_graph_equals_eager(weights):
    chips = np.concatenate([crop_chips(fr, [b])[0] for fr, b in zip(_frames(seed=1), BOXES)])
    a = MultitaskEngine(weights, device="cuda", compile=False, cuda_graph=True, max_batch=4).run_packed(chips)
    b = MultitaskEngine(weights, device="cuda", compile=False, cuda_graph=False, max_batch=4).run_packed(chips)
    np.testing.assert_array_equal(a, b)
    # same whether one face at a time (B=1 graph) or batched (zero-padded B=4 and B=2 graphs)
    e = MultitaskEngine(weights, device="cuda", compile=False, cuda_graph=True, max_batch=4)
    one = np.concatenate([e.run_packed(chips[i:i + 1]) for i in range(len(chips))])
    np.testing.assert_allclose(one, a, atol=0.05)
