"""Training of (3) the temporal encoder (TDNN) and (4b) the Mimi-style tokenizer (no labels, speaker removed
adversarially).

    python facefeat/train_seq.py --arch tdnn  --model t --out <runs>/tdnn_t
    python facefeat/train_seq.py --arch codec --model t --out <runs>/codec_t --n-q 8 --K 256

Data: seqdata.py's cache (normalized (1) vectors, 25 Hz). Input = 86 dims + 1 dim for face presence.
- tdnn: predict (1) at the current frame and 1, 2, 4, 8 frames ahead (autoregressive predictive coding). Output 128
  dims, 25 Hz
- codec: reconstruct the input itself (12.5 Hz tokens, RVQ; the number of codebooks used is random during training)
Both put an adversary that predicts the speaker from the encoder output (after quantization for codec) averaged over
a 10 s window, with gradient reversal (weight ``--adv`` ramped up from 0 over the first 20%). With
``--adv-mode confusion``, instead of reversal, the encoder gets a loss pushing the adversary's output (adversary
weights frozen) toward the uniform distribution (lower bound log #speakers) (reversal can grow the adversary's loss
without bound, and training sometimes collapsed late). Evaluation on val speakers: per-group reconstruction
correlation and L1 of (1).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "facefeat"))
sys.path.insert(0, str(ROOT / "src"))
from models import APCHeads, FaceCodec, SpeakerAdversary, TDNNEncoder  # noqa: E402
from seqdata import CACHE, SeqSet  # noqa: E402

GROUP_SLICES = {"emo": slice(0, 7), "va": slice(7, 9), "au": slice(9, 29), "bs": slice(29, 81), "rot": slice(81, 84),
                "gaze": slice(84, 86)}


def group_metrics(pred, tgt, valid):
    """pred, tgt [N,T,86] (normalized values) -> per-group correlation (mean of per-dim Pearson) and L1."""
    v = valid.reshape(-1)
    p = pred.reshape(-1, pred.shape[-1])[v]
    t = tgt.reshape(-1, tgt.shape[-1])[v]
    pc, tc = p - p.mean(0), t - t.mean(0)
    r = (pc * tc).sum(0) / (np.sqrt((pc ** 2).sum(0) * (tc ** 2).sum(0)) + 1e-8)
    out = {f"r_{g}": round(float(np.mean(r[s])), 4) for g, s in GROUP_SLICES.items()}
    out["r_all"] = round(float(np.mean(r)), 4)
    out["l1"] = round(float(np.abs(p - t).mean()), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["tdnn", "codec"], required=True)
    ap.add_argument("--model", default="t", help="base model (t = py-feat v28, n = nano)")
    ap.add_argument("--data", default=None,
                    help="cache name (default paraling_<model>; baseline-subtracted version: paraling_t_rb60)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--win", type=int, default=250)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--adv", type=float, default=0.5,
                    help="gradient-reversal weight of the speaker adversary (0 = no adversary)")
    ap.add_argument("--adv-mode", default="grl", choices=["grl", "confusion"],
                    help="how the adversary loss is fed back to the encoder")
    ap.add_argument("--adv-n", type=int, default=1, help="number of adversaries")
    ap.add_argument("--adv-reset", type=int, default=0,
                    help="re-initialize one adversary every this many steps (0 = never)")
    ap.add_argument("--adv-lr-mult", type=float, default=1.0, help="learning-rate multiplier for the adversaries")
    ap.add_argument("--n-q", type=int, default=8)
    ap.add_argument("--K", type=int, default=256)
    ap.add_argument("--commit", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--gpu", default="0")
    a = ap.parse_args()

    import os

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", a.gpu)
    dev = torch.device("cuda")
    cap = torch.cuda.get_device_capability()[0]
    # Pascal/Maxwell (1080 Ti, TITAN X) are very slow at fp16, so stay in fp32
    amp = torch.bfloat16 if cap >= 8 else torch.float16 if cap >= 7 else torch.float32
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    log = open(out / "log.jsonl", "a")

    tag = a.data or f"paraling_{a.model}"
    tr = SeqSet(CACHE / f"{tag}_train.npz", a.win)
    dv = SeqSet(CACHE / f"{tag}_dev.npz", a.win, speaker_index=tr.speaker_index)
    n_spk = len(tr.speaker_index)
    D = tr.x.shape[1]
    print(f"train windows {len(tr)}, speakers {n_spk}, val windows {len(dv)}, D={D}, {amp}", flush=True)
    rng = np.random.default_rng(0)
    dv_idx = np.sort(rng.choice(len(dv), min(2000, len(dv)), replace=False))

    if a.arch == "tdnn":
        net = TDNNEncoder(D + 1).to(dev)
        heads = APCHeads(128, D).to(dev)
        zdim = 128
        params = list(net.parameters()) + list(heads.parameters())
    else:
        net = FaceCodec(D + 1, D, n_q=a.n_q, K=a.K).to(dev)
        heads = None
        zdim = 128
        params = list(net.parameters())
    # Adversaries: --adv-n in parallel (mean loss), one re-initialized every --adv-reset steps (prevents an encoder
    # that fools only a particular adversary)
    advs = torch.nn.ModuleList([SpeakerAdversary(zdim, n_spk) for _ in range(a.adv_n)]).to(dev)
    adv = advs
    opt = torch.optim.AdamW([{"params": params}, {"params": advs.parameters(), "lr": a.lr * a.adv_lr_mult}], lr=a.lr,
                            weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)

    def run(xb, vb, train=True, n_q=None):
        x = torch.from_numpy(xb).to(dev)
        v = torch.from_numpy(vb).to(dev)
        inp = torch.cat([x, v.unsqueeze(-1).float()], -1)
        with torch.autocast("cuda", dtype=amp, enabled=amp != torch.float32):
            if a.arch == "tdnn":
                z = net(inp)
                loss, parts = heads.loss(z.float(), x, v)
                pred = heads.heads[0](z.float())
                zv = v
                aux = {f"apc{k}": p for k, p in parts.items()}
            else:
                vt = v.view(v.shape[0], -1, 2).any(-1)
                if train and n_q is None:
                    n_q = int(rng.integers(1, a.n_q + 1))
                pred, codes, commit, z = net(inp, n_q, vt)
                pred = pred.float()
                rec = ((pred - x).abs().mean(-1) * v.float()).sum() / v.float().sum().clamp_min(1)
                loss = rec + a.commit * commit
                zv = vt
                aux = {"rec": float(rec), "commit": float(commit), "n_q": n_q}
        return loss, pred, z.float(), zv, aux

    step, t0 = 0, time.time()
    ck = out / "last.pt"
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=False)
        net.load_state_dict(c["net"])
        adv.load_state_dict(c["adv"])
        if heads is not None:
            heads.load_state_dict(c["heads"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        step = c["step"]
        print(f"resumed: step {step}", flush=True)
    run_aux: dict = {}
    while step < a.steps:
        net.train()
        idx = rng.integers(0, len(tr), a.bs)
        xb, vb, sb = tr.batch(idx, rng)
        loss, _, z, zv, aux = run(xb, vb)
        lam = a.adv * min(1.0, step / (0.2 * a.steps))
        spk = torch.from_numpy(sb).to(dev)
        if a.adv_reset and step and step % a.adv_reset == 0:
            k = (step // a.adv_reset) % a.adv_n
            for mod in advs[k].modules():
                if isinstance(mod, torch.nn.Linear):
                    mod.reset_parameters()
                    for prm in mod.parameters():
                        opt.state.pop(prm, None)
        conf = None
        if a.adv_mode == "confusion":
            all_logits = [m_(z, zv, 0.0) for m_ in advs]          # adversary training (no gradient back into z)
            if lam > 0:                                            # encoder: push frozen adversaries to uniform
                conf = sum(-F.log_softmax(torch.func.functional_call(
                    m_, {k: v.detach() for k, v in m_.named_parameters()}, (z, zv, None)).float(), -1).mean()
                    for m_ in advs) / len(advs) - math.log(n_spk)
        else:
            all_logits = [m_(z, zv, lam) for m_ in advs]
        logits = all_logits[0]
        adv_loss = sum(F.cross_entropy(lg, spk) for lg in all_logits) / len(all_logits)
        adv_acc = float((logits.argmax(-1) == spk).float().mean())
        total = loss + adv_loss + (lam * conf if conf is not None else 0.0)
        opt.zero_grad(set_to_none=True)
        scaler.scale(total).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params + list(adv.parameters()), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        extra = {"adv_conf": float(conf)} if conf is not None else {}
        for k, v in {**aux, "loss": float(loss), "adv_ce": float(adv_loss), "adv_acc": adv_acc, **extra}.items():
            run_aux[k] = run_aux.get(k, 0.0) + v
        if step % 200 == 0:
            print(f"step {step} " + " ".join(f"{k} {v / 200:.4f}" for k, v in run_aux.items())
                  + f" lam {lam:.2f} {200 * a.bs / (time.time() - t0):.0f} win/s", flush=True)
            run_aux, t0 = {}, time.time()
        if step % a.eval_every == 0 or step == a.steps:
            net.eval()
            res = {"step": step}
            for nq in ([None] if a.arch == "tdnn" else sorted({1, 2, 4, a.n_q})):
                P, X, V = [], [], []
                with torch.no_grad():
                    for j in range(0, len(dv_idx), 128):
                        xb, vb, _ = dv.batch(dv_idx[j:j + 128], None, jitter=False)
                        _, pred, _, _, _ = run(xb, vb, train=False, n_q=nq)
                        P.append(pred.float().cpu().numpy())
                        X.append(xb)
                        V.append(vb)
                m = group_metrics(np.concatenate(P), np.concatenate(X), np.concatenate(V))
                res.update({(f"q{nq}_{k}" if nq else k): v for k, v in m.items()})
            print(json.dumps(res), flush=True)
            log.write(json.dumps(res) + "\n")
            log.flush()
            torch.save({"net": net.state_dict(), "adv": adv.state_dict(),
                        "heads": heads.state_dict() if heads is not None else None, "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step, "args": vars(a), "names": tr.names}, ck)


if __name__ == "__main__":
    main()
