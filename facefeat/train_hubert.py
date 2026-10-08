"""(4a) HuBERT 型の自己教師あり学習（12.5 Hz のトークン。因果版と双方向版）。

    # 1 回目: (1) の 2 フレーム分（172 次元）を k-means した単位を当てる
    python facefeat/train_hubert.py kmeans --data paraling_t --out <runs>/hubert_km1_t.pt
    python facefeat/train_hubert.py train  --targets <runs>/hubert_km1_t.pt --causal --out <runs>/hubert1_t_causal
    # 2 回目: 1 回目のモデルの中間層（--layer）を k-means した単位を当てる
    python facefeat/train_hubert.py kmeans --data paraling_t --src <runs>/hubert1_t_causal --layer 4 --out <runs>/hubert_km2_t.pt
    python facefeat/train_hubert.py train  --targets <runs>/hubert_km2_t.pt --causal --out <runs>/hubert2_t_causal

データは seqdata.py のキャッシュ（train_seq.py と同じ）。入力 = 86 次元 ＋ 顔の有無の 1 次元、25 Hz。
損失は隠したトークンの単位の交差エントロピー（顔が 2 フレームともあるトークンだけ）。最終層の特徴から話者を当てる敵を置き、
勾配を反転する（``--adv``）。評価は検証の話者で、隠したところの単位の正解率と、隠さずに通した最終層の特徴から (1) を
線形（リッジ回帰）に復元したときの群ごとの相関（検証の窓の前半で当てはめ、後半で測る）。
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
from models import FaceHubert, SpeakerAdversary, span_mask  # noqa: E402
from seqdata import CACHE, SeqSet  # noqa: E402
from train_seq import group_metrics  # noqa: E402


def _inp(xb, vb, dev):
    x = torch.as_tensor(xb, device=dev)
    v = torch.as_tensor(vb, device=dev)
    return x, v, torch.cat([x, v.unsqueeze(-1).float()], -1)


def load_run(run, dev):
    c = torch.load(Path(run) / "last.pt", map_location="cpu", weights_only=False)
    a = c["args"]
    net = FaceHubert(c["in_dim"], a["d"], a["layers"], c["n_units"], a["causal"])
    net.load_state_dict(c["net"])
    return net.to(dev).eval(), a, c


class Targets:
    """単位を付ける: k-means の中心（``kmeans`` の出力）に一番近いものの番号。顔が欠けたトークンは -100。"""

    def __init__(self, path, dev):
        k = torch.load(path, map_location="cpu", weights_only=False)
        self.src, self.layer = k["src"], k["layer"]
        self.C = k["centroids"].to(dev)
        self.mean, self.std = k["mean"].to(dev), k["std"].to(dev)
        self.K = len(self.C)
        self.teacher = load_run(self.src, dev)[0] if self.src != "input" else None

    @torch.no_grad()
    def feats(self, x, v, inp):
        if self.teacher is None:
            f = torch.cat([x[:, 0::2], x[:, 1::2]], -1)                  # [B,T/2,172]
        else:
            f = self.teacher.features(inp, self.layer).float()
        return (f - self.mean) / self.std

    @torch.no_grad()
    def __call__(self, x, v, inp):
        f = self.feats(x, v, inp)
        d = (f.unsqueeze(-2) - self.C).pow(2).sum(-1) if f.shape[-1] < 64 else \
            f.pow(2).sum(-1, keepdim=True) - 2 * f @ self.C.T + self.C.pow(2).sum(-1)
        u = d.argmin(-1)
        vt = v[:, 0::2] & v[:, 1::2]
        return torch.where(vt, u, torch.full_like(u, -100))


def kmeans_gpu(X, K, iters=40, seed=0):
    g = torch.Generator(device=X.device).manual_seed(seed)
    # k-means++ の簡易版（候補を絞って）
    C = X[torch.randint(0, len(X), (1,), device=X.device, generator=g)]
    sub = X[torch.randperm(len(X), device=X.device, generator=g)[:200000]]
    for _ in range(1, K):
        d = torch.cdist(sub, C).min(1).values.pow(2)
        C = torch.cat([C, sub[torch.multinomial(d / d.sum(), 1, generator=g)]])
    for it in range(iters):
        assign = torch.cat([torch.cdist(X[i:i + 65536], C).argmin(1) for i in range(0, len(X), 65536)])
        cnt = torch.bincount(assign, minlength=K).float()
        S = torch.zeros_like(C).index_add_(0, assign, X)
        newC = S / cnt.clamp_min(1)[:, None]
        empty = cnt == 0
        if empty.any():                                                   # 空のクラスタは無作為な点で埋め直す
            newC[empty] = X[torch.randint(0, len(X), (int(empty.sum()),), device=X.device, generator=g)]
        shift = float((newC - C).norm(dim=1).mean())
        C = newC
        if it % 10 == 0 or it == iters - 1:
            p = cnt / cnt.sum()
            ent = float(-(p[p > 0] * p[p > 0].log()).sum() / math.log(K))
            print(f"k-means it {it}: 移動 {shift:.4f}、使われているクラスタ {int((cnt > 0).sum())}/{K}、"
                  f"正規化エントロピー {ent:.3f}", flush=True)
    return C


def cmd_kmeans(a):
    dev = torch.device("cuda")
    tr = SeqSet(CACHE / f"{a.data}_train.npz", 250)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(tr), min(a.n_windows, len(tr)), replace=False)
    teacher = load_run(a.src, dev)[0] if a.src != "input" else None
    F_ = []
    for j in range(0, len(idx), 128):
        xb, vb, _ = tr.batch(idx[j:j + 128], None, jitter=False)
        x, v, inp = _inp(xb, vb, dev)
        with torch.no_grad():
            f = torch.cat([x[:, 0::2], x[:, 1::2]], -1) if teacher is None else teacher.features(inp, a.layer).float()
        vt = v[:, 0::2] & v[:, 1::2]
        F_.append(f[vt][::a.stride])
    X = torch.cat(F_)
    mean, std = X.mean(0), X.std(0) + 1e-4
    X = (X - mean) / std
    print(f"k-means: {len(X)} トークン × {X.shape[1]} 次元 → K={a.K}", flush=True)
    C = kmeans_gpu(X, a.K, a.iters)
    torch.save({"centroids": C.cpu(), "mean": mean.cpu(), "std": std.cpu(), "src": a.src, "layer": a.layer,
                "data": a.data, "K": a.K}, a.out)
    print(f"→ {a.out}", flush=True)


def ridge_decode(Z, Y, lam=1.0):
    """Z [N,d]・Y [N,k] → 線形の復元の重み（バイアス込み）。"""
    Z1 = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device)], 1).double()
    A = Z1.T @ Z1 + lam * torch.eye(Z1.shape[1], device=Z.device, dtype=torch.float64)
    return torch.linalg.solve(A, Z1.T @ Y.double()).float()


def cmd_train(a):
    dev = torch.device("cuda")
    cap = torch.cuda.get_device_capability()[0]
    amp = torch.bfloat16 if cap >= 8 else torch.float16 if cap >= 7 else torch.float32
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    log = open(out / "log.jsonl", "a")
    tgt = Targets(a.targets, dev)
    kinfo = torch.load(a.targets, map_location="cpu", weights_only=False)
    tag = a.data or kinfo["data"]
    tr = SeqSet(CACHE / f"{tag}_train.npz", a.win)
    dv = SeqSet(CACHE / f"{tag}_dev.npz", a.win, speaker_index=tr.speaker_index)
    n_spk, D = len(tr.speaker_index), tr.x.shape[1]
    print(f"学習の窓 {len(tr)}・話者 {n_spk}、検証の窓 {len(dv)}、D={D}、単位 {tgt.K}（{tgt.src} 層 {tgt.layer}）、"
          f"{'因果' if a.causal else '双方向'}、{amp}", flush=True)
    rng = np.random.default_rng(0)
    gen = torch.Generator(device=dev).manual_seed(0)
    dv_idx = np.sort(rng.choice(len(dv), min(2000, len(dv)), replace=False))

    net = FaceHubert(D + 1, a.d, a.layers, tgt.K, a.causal).to(dev)
    adv = SpeakerAdversary(a.d, n_spk).to(dev)
    params = list(net.parameters())
    opt = torch.optim.AdamW([{"params": params}, {"params": adv.parameters()}], lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 2000) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)

    step, t0 = 0, time.time()
    ck = out / "last.pt"
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=False)
        net.load_state_dict(c["net"])
        adv.load_state_dict(c["adv"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        step = c["step"]
        print(f"再開: step {step}", flush=True)
    run_aux: dict = {}
    while step < a.steps:
        net.train()
        xb, vb, sb = tr.batch(rng.integers(0, len(tr), a.bs), rng)
        x, v, inp = _inp(xb, vb, dev)
        u = tgt(x, v, inp)                                               # [B,T/2]
        m = span_mask(u.shape[0], u.shape[1], a.mask_p, a.mask_span, dev, gen)
        with torch.autocast("cuda", dtype=amp, enabled=amp != torch.float32):
            logits, z = net(inp, m)
        logits, z = logits.float(), z.float()
        um = torch.where(m, u, torch.full_like(u, -100))
        loss = F.cross_entropy(logits.reshape(-1, tgt.K), um.reshape(-1), ignore_index=-100)
        if a.unmasked_w > 0:
            uu = torch.where(~m, u, torch.full_like(u, -100))
            loss = loss + a.unmasked_w * F.cross_entropy(logits.reshape(-1, tgt.K), uu.reshape(-1), ignore_index=-100)
        lam = a.adv * min(1.0, step / (0.2 * a.steps))
        vt = v[:, 0::2] | v[:, 1::2]
        spk = torch.as_tensor(sb, device=dev)
        alog = adv(z, vt, lam)
        adv_loss = F.cross_entropy(alog, spk)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss + adv_loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params + list(adv.parameters()), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        ok = um != -100
        acc = float((logits.argmax(-1)[ok] == um[ok]).float().mean()) if ok.any() else 0.0
        for k, val in {"loss": float(loss), "acc_m": acc, "adv_ce": float(adv_loss),
                       "adv_acc": float((alog.argmax(-1) == spk).float().mean())}.items():
            run_aux[k] = run_aux.get(k, 0.0) + val
        if step % 200 == 0:
            print(f"step {step} " + " ".join(f"{k} {val / 200:.4f}" for k, val in run_aux.items())
                  + f" lam {lam:.2f} {200 * a.bs / (time.time() - t0):.0f} win/s", flush=True)
            run_aux, t0 = {}, time.time()
        if step % a.eval_every == 0 or step == a.steps:
            res = {"step": step, **evaluate(net, tgt, dv, dv_idx, dev, amp, a)}
            print(json.dumps(res), flush=True)
            log.write(json.dumps(res) + "\n")
            log.flush()
            torch.save({"net": net.state_dict(), "adv": adv.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step, "args": vars(a), "names": tr.names,
                        "in_dim": D + 1, "n_units": tgt.K, "data": tag}, ck)


@torch.no_grad()
def evaluate(net, tgt, dv, dv_idx, dev, amp, a):
    net.eval()
    gen = torch.Generator(device=dev).manual_seed(1)
    Z, Y, V, hit, n = [], [], [], 0, 0
    for j in range(0, len(dv_idx), 128):
        xb, vb, _ = dv.batch(dv_idx[j:j + 128], None, jitter=False)
        x, v, inp = _inp(xb, vb, dev)
        u = tgt(x, v, inp)
        m = span_mask(u.shape[0], u.shape[1], a.mask_p, a.mask_span, dev, gen)
        with torch.autocast("cuda", dtype=amp, enabled=amp != torch.float32):
            logits, _ = net(inp, m)
            _, z = net(inp)
        ok = m & (u != -100)
        hit += int((logits.float().argmax(-1)[ok] == u[ok]).sum())
        n += int(ok.sum())
        Z.append(z.float())
        Y.append(torch.cat([x[:, 0::2], x[:, 1::2]], -1))                # トークンごとの 2 フレーム分
        V.append(v)
    Z, Y, V = torch.cat(Z), torch.cat(Y), torch.cat(V)
    h = len(Z) // 2
    vt = V[:, 0::2] & V[:, 1::2]
    W = ridge_decode(Z[:h][vt[:h]], Y[:h][vt[:h]])
    P = torch.cat([Z[h:], torch.ones(*Z[h:].shape[:2], 1, device=dev)], -1) @ W   # [N,T/2,172]
    B, Tq, _ = P.shape
    P = P.view(B, Tq, 2, -1).reshape(B, 2 * Tq, -1)
    Yf = Y[h:].view(B, Tq, 2, -1).reshape(B, 2 * Tq, -1)
    met = group_metrics(P.cpu().numpy(), Yf.cpu().numpy(), V[h:].cpu().numpy())
    return {"acc_masked": round(hit / max(n, 1), 4), **{f"lin_{k}": val for k, val in met.items()}}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kmeans")
    k.add_argument("--data", default="paraling_t")
    k.add_argument("--src", default="input", help="input = (1) の 2 フレーム分、または 1 回目の run の dir")
    k.add_argument("--layer", type=int, default=None)
    k.add_argument("--K", type=int, default=256)
    k.add_argument("--n-windows", type=int, default=40000)
    k.add_argument("--stride", type=int, default=2, help="窓の中のトークンを何個おきに使うか")
    k.add_argument("--iters", type=int, default=40)
    k.add_argument("--out", required=True)
    k.add_argument("--gpu", default="0")
    t = sub.add_parser("train")
    t.add_argument("--targets", required=True)
    t.add_argument("--data", default=None, help="既定は k-means と同じキャッシュ")
    t.add_argument("--causal", action="store_true")
    t.add_argument("--out", required=True)
    t.add_argument("--d", type=int, default=256)
    t.add_argument("--layers", type=int, default=6)
    t.add_argument("--steps", type=int, default=60000)
    t.add_argument("--bs", type=int, default=64)
    t.add_argument("--win", type=int, default=250)
    t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--mask-p", type=float, default=0.08)
    t.add_argument("--mask-span", type=int, default=5, help="隠す区間のトークン数（5 = 0.4 秒）")
    t.add_argument("--unmasked-w", type=float, default=0.0)
    t.add_argument("--adv", type=float, default=0.5)
    t.add_argument("--eval-every", type=int, default=2000)
    t.add_argument("--gpu", default="0")
    a = ap.parse_args()
    import os

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", a.gpu)
    (cmd_kmeans if a.cmd == "kmeans" else cmd_train)(a)


if __name__ == "__main__":
    main()
