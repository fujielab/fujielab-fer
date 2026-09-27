"""py-feat v28（教師）の全出力を、軽い backbone の生徒に蒸留する（ラベルは使わない）。

    python distill/train.py --data /home/fujie/data/fer_distill --benchpack <...>/benchpack.pkl \\
        --teacher ~/data/weights/face_multitask_v28.safetensors --backbone convnextv2_atto.fcmae_ft_in1k \\
        --out <...>/runs/atto --gpu 0

- データ: extract_faces.py の JPEG のチップ（256×256）。CPU では読むだけで、復号（nvJPEG）と拡張は GPU で
  （silver7 は CPU が 8 コアしかない）。
- 教師と生徒は同じ拡張の入力を見る（その場で教師の出力を作る = オンラインの蒸留）。拡張: アフィン（回転・拡大・
  平行移動）・左右反転・明るさ・コントラスト・彩度・白黒・ぼかし・低解像度。
- 生徒: 同じ頭（_pyfeat_v2.MultitaskV28）で backbone だけを替える。backbone は ImageNet の事前学習、頭は形が
  同じなら教師の重みから始める。
- 損失: 表情 KL・AU の BCE・視線の 180 ビンの KL・VA・メッシュ・姿勢・ブレンドシェイプの L1（教師の出力の標準偏差で
  割る）。重みの EMA を評価・保存する。
- 評価（エポックごと）: 取り分けた顔での教師との一致、ベンチマークの集合（benchpack）での UA・CCC・AU の F1・AUC。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fujielab_fer._pyfeat_v2 import MultitaskV28

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255
AU5_IDX = [0, 1, 2, 4, 9]   # AU01・AU02・AU04・AU06・AU12 の、20 AU の中の位置


# ============================================================ データ
def load_index(root: Path, val_mod: int = 50):
    """全ソースの索引 → (files, file_id, off, len, source, is_val)。検証は元の動画・画像ごとに 1/val_mod を取り分ける。"""
    files, fid, off, ln, src, val = [], [], [], [], [], []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for idx in sorted(d.glob("w*.idx.jsonl")):
            files.append(str(idx).replace(".idx.jsonl", ".bin"))
            k = len(files) - 1
            for line in open(idx):
                r = json.loads(line)
                fid.append(k)
                off.append(r["off"])
                ln.append(r["len"])
                src.append(d.name)
                val.append(int(hashlib.md5(r["path"].encode()).hexdigest()[:8], 16) % val_mod == 0)
    return files, np.array(fid, np.int32), np.array(off, np.int64), np.array(ln, np.int32), np.array(src), \
        np.array(val, bool)


class Chips(torch.utils.data.Dataset):
    def __init__(self, files, fid, off, ln):
        self.files, self.fid, self.off, self.ln = files, fid, off, ln
        self._mm = {}

    def __len__(self):
        return len(self.fid)

    def __getitem__(self, i):
        k = int(self.fid[i])
        mm = self._mm.get(k)
        if mm is None:
            mm = self._mm[k] = np.memmap(self.files[k], dtype=np.uint8, mode="r")
        o = int(self.off[i])
        return torch.from_numpy(np.array(mm[o:o + int(self.ln[i])]))


def collate(b):
    return b


def decode(jpgs, dev):
    from torchvision.io import decode_jpeg

    return torch.stack(decode_jpeg(jpgs, device=dev)).float()        # [B,3,256,256] RGB 0〜255


# ============================================================ GPU での拡張
def augment(x, g: torch.Generator | None = None):
    B, dev = x.shape[0], x.device
    r = lambda *s: torch.rand(*s, device=dev, generator=g)
    # アフィン（確率 0.8）
    ang = (r(B) * 2 - 1) * math.radians(12)
    sc = 1.0 / (0.9 + r(B) * 0.22)                         # 出力の座標 → 入力の座標の倍率（>1 で縮小に見える）
    tx, ty = (r(B) * 2 - 1) * 0.06, (r(B) * 2 - 1) * 0.06
    flip = torch.where(r(B) < 0.5, -1.0, 1.0)
    use = r(B) < 0.8
    ang, sc, tx, ty = ang * use, torch.where(use, sc, 1.0), tx * use, ty * use
    cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    # 色
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    sat = (0.6 + r(B, 1, 1, 1) * 0.8)
    sat = torch.where(r(B, 1, 1, 1) < 0.05, torch.zeros_like(sat), sat)   # 5% は白黒
    x = gray + (x - gray) * sat
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * (0.7 + r(B, 1, 1, 1) * 0.6) + mean                   # コントラスト
    x = x * (0.7 + r(B, 1, 1, 1) * 0.6)                                   # 明るさ
    # 低解像度（15%）・ぼかし（10%）
    low = r(B) < 0.15
    if low.any():
        s = int(48 + float(r(1)) * 80)
        y = F.interpolate(F.interpolate(x[low], size=(s, s), mode="bilinear", antialias=True, align_corners=False),
                          size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = x.clone()
        x[low] = y
    blur = r(B) < 0.10
    if blur.any():
        from torchvision.transforms.v2.functional import gaussian_blur

        x = x.clone()
        x[blur] = gaussian_blur(x[blur], kernel_size=[7, 7], sigma=[0.5 + float(r(1)) * 1.5] * 2)
    return x.clamp(0, 255)


def to_input(x256, size=224):
    x = F.interpolate(x256, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return ((x - MEAN.to(x.device)) / STD.to(x.device)).contiguous(memory_format=torch.channels_last)


# ============================================================ モデル
def load_teacher(path, dev):
    from safetensors.torch import load_file

    sd = load_file(path, device="cpu")
    t = MultitaskV28()
    t.load_pyfeat_state_dict(sd)
    t.afg.fuse()
    t = t.to(dev).eval().to(memory_format=torch.channels_last)
    for p in t.parameters():
        p.requires_grad_(False)
    return t, {k: v for k, v in sd.items() if not k.startswith("log_var_")}


def make_student(cfg, teacher_sd, dev, drop_path, init_heads=True):
    s = MultitaskV28(cfg, pretrained_backbone=True, drop_path_rate=drop_path)
    if init_heads:
        own = s.state_dict()
        cp = {k: v for k, v in teacher_sd.items() if not k.startswith("backbone.") and k in own
              and own[k].shape == v.shape}
        s.load_state_dict(cp, strict=False)
        print(f"生徒の頭を教師から初期化: {len(cp)} / {sum(not k.startswith('backbone.') for k in own)} 個のテンソル",
              flush=True)
    # AFG の BN を畳み込みに畳んでおく（学習中にバッチの統計で BN の running の値が壊れるのを避ける。推論の形とも同じ）
    s.afg.fuse()
    return s.to(dev).to(memory_format=torch.channels_last)


class EMA:
    def __init__(self, model, decay):
        import copy

        self.m = copy.deepcopy(model).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model, step):
        d = min(self.decay, (1 + step) / (10 + step))
        ms, es = list(model.state_dict().values()), list(self.m.state_dict().values())
        fl = [(e, m) for e, m in zip(es, ms) if e.dtype.is_floating_point]
        torch._foreach_mul_([e for e, _ in fl], d)
        torch._foreach_add_([e for e, _ in fl], [m for _, m in fl], alpha=1 - d)
        for e, m in zip(es, ms):
            if not e.dtype.is_floating_point:
                e.copy_(m)


# ============================================================ 損失
def teacher_out(t, x):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        o = t(x, gaze_logits=True)
    return {k: v.float() for k, v in o.items()}


def finite_rows(o: dict) -> torch.Tensor:
    """どの出力も有限な行（顔）。fp16 の教師がまれに NaN を出す顔を、統計・損失から外す。"""
    return torch.stack([torch.isfinite(v).flatten(1).all(1) for v in o.values()]).all(0)


def losses(s, t, st):
    L = {}
    L["emo"] = F.kl_div(F.log_softmax(s["emotion_logits"].float(), -1), F.softmax(t["emotion_logits"], -1),
                        reduction="batchmean")
    L["au"] = F.binary_cross_entropy(s["au"].float().clamp(1e-4, 1 - 1e-4), t["au"].clamp(0, 1))
    L["va"] = ((s["va"].float() - t["va"]).abs() / st["va"]).mean()
    L["mesh"] = ((s["mesh"].float() - t["mesh"]).abs() / st["mesh"]).mean()
    L["pose"] = ((s["pose"].float() - t["pose"]).abs() / st["pose"]).mean()
    L["bs"] = ((s["blendshapes"].float() - t["blendshapes"]).abs() / st["bs"]).mean()
    L["gaze"] = F.kl_div(F.log_softmax(s["gaze_logits"].float(), -1).flatten(0, 1),
                         F.softmax(t["gaze_logits"], -1).flatten(0, 1), reduction="batchmean")
    return L


W = {"emo": 1.0, "au": 1.0, "va": 1.0, "mesh": 1.0, "pose": 0.5, "bs": 0.5, "gaze": 0.3}


# ============================================================ 評価
@torch.no_grad()
def predict(model, jpgs, dev, bs=128, size=None):
    size = size or model.cfg["image_size"]
    outs = []
    for i in range(0, len(jpgs), bs):
        x = to_input(decode([torch.frombuffer(bytearray(j), dtype=torch.uint8) if isinstance(j, bytes) else j
                             for j in jpgs[i:i + bs]], dev), size)
        with torch.autocast("cuda", dtype=torch.float16):
            o = model(x)
        outs.append({"emo": F.softmax(o["emotion_logits"].float(), -1).cpu(), "va": o["va"].float().cpu(),
                     "au": o["au"].float().cpu(), "mesh": o["mesh"].float().cpu(), "pose": o["pose"].float().cpu(),
                     "gaze": o["gaze"].float().cpu()})
    return {k: torch.cat([o[k] for o in outs]).numpy() for k in outs[0]}


def ua(y, p):
    return 100 * np.mean([np.mean(p[y == c] == c) for c in np.unique(y)])


def ccc(x, y):
    return 2 * np.cov(x, y, bias=True)[0, 1] / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)


def au_scores(gt, pr):
    from sklearn.metrics import f1_score, roc_auc_score

    f1s, aucs = [], []
    for j in range(gt.shape[1]):
        m = ~np.isnan(gt[:, j])
        y = gt[m, j].astype(int)
        if 0 < y.sum() < len(y):
            f1s.append(f1_score(y, pr[m, j] >= 0.5) * 100)
            aucs.append(roc_auc_score(y, pr[m, j]) * 100)
    return float(np.mean(f1s)), float(np.mean(aucs))


def evaluate(model, teacher, bench, val_jpgs, dev):
    res = {}
    # 取り分けた顔: 教師との一致
    so, to = predict(model, val_jpgs, dev), predict(teacher, val_jpgs, dev)
    res["val_emo_agree"] = float((so["emo"].argmax(1) == to["emo"].argmax(1)).mean() * 100)
    res["val_va_mae"] = float(np.abs(so["va"] - to["va"]).mean())
    res["val_au_mae"] = float(np.abs(so["au"] - to["au"]).mean())
    res["val_mesh_px"] = float(np.abs(so["mesh"][..., :2] - to["mesh"][..., :2]).mean() * 256)
    res["val_gaze_deg"] = float(np.degrees(np.abs(so["gaze"] - to["gaze"])).mean())
    res["val_pose_mae"] = float(np.abs(so["pose"][:, :3] - to["pose"][:, :3]).mean())
    for name, S in bench["sets"].items():
        sel = np.arange(len(S["jpg"]))
        if name == "disfa":
            sel = sel[::3]
        p = predict(model, [S["jpg"][i] for i in sel], dev)
        if (S["emo"][sel] >= 0).any():
            m = S["emo"][sel] >= 0
            res[f"{name}_ua"] = ua(S["emo"][sel][m], p["emo"][m].argmax(1))
            res[f"{name}_ua_teacher"] = ua(S["emo"][sel][m], S["ref_emo"][sel][m].argmax(1))
            res[f"{name}_agree"] = float((p["emo"].argmax(1) == S["ref_emo"][sel].argmax(1)).mean() * 100)
        va = S["va"][sel]
        ok = np.isfinite(va).all(1) & (np.abs(va) <= 1).all(1)
        if ok.sum() > 10:
            res[f"{name}_ccc_v"], res[f"{name}_ccc_a"] = (ccc(p["va"][ok, j], va[ok, j]) for j in range(2))
            res[f"{name}_ccc_v_teacher"] = ccc(S["ref_va"][sel][ok, 0], va[ok, 0])
        gt = S["au"][sel]
        if np.isfinite(gt).any():
            res[f"{name}_au_f1"], res[f"{name}_au_auc"] = au_scores(gt, p["au"][:, AU5_IDX])
            res[f"{name}_au_f1_teacher"], res[f"{name}_au_auc_teacher"] = au_scores(gt, S["ref_au"][sel][:, AU5_IDX])
    return {k: round(float(v), 4) for k, v in res.items()}


# ============================================================ 学習
def save_student(model, path, cfg, meta):
    from safetensors.torch import save_file

    sd = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
    save_file(sd, str(path), metadata={"config": json.dumps(cfg), "meta": json.dumps(meta)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--benchpack", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--backbone", default="convnextv2_atto.fcmae_ft_in1k")
    ap.add_argument("--afg-channels", type=int, default=512, help="AU・メッシュなどの頭の幅（512 = 教師と同じ）")
    ap.add_argument("--input-size", type=int, default=224, help="生徒の入力の大きさ（32 の倍数。教師は 224 のまま）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--epoch-size", type=int, default=400_000)
    ap.add_argument("--bs", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1500)
    ap.add_argument("--drop-path", type=float, default=0.05)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--no-init-heads", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="試験用: この数で打ち切る")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--compile", action="store_true", help="教師の推論・生徒の学習の forward を torch.compile で")
    a = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", a.gpu)
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1, ensure_ascii=False))
    log = open(out / "log.jsonl", "a")

    files, fid, off, ln, src, isval = load_index(Path(a.data))
    tr = np.where(~isval)[0]
    va_idx = np.where(isval)[0]
    rng = np.random.default_rng(0)
    va_idx = np.sort(rng.choice(va_idx, min(4000, len(va_idx)), replace=False))
    srcs, cnt = np.unique(src[tr], return_counts=True)
    print(f"学習 {len(tr)} 顔 {dict(zip(srcs, cnt.tolist()))}、検証 {len(va_idx)} 顔", flush=True)
    ds = Chips(files, fid, off, ln)
    val_jpgs = [ds[i] for i in va_idx]
    with open(a.benchpack, "rb") as f:
        bench = pickle.load(f)

    teacher, tsd = load_teacher(a.teacher, dev)
    scfg = {"backbone": a.backbone, "afg_channels": a.afg_channels, "image_size": a.input_size}
    student = make_student(scfg, tsd, dev, a.drop_path, init_heads=not a.no_init_heads)
    if not (out / "last.pt").exists():
        # 生徒の proj の出力の大きさを教師に合わせる（教師から写した頭が想定する範囲に入れる。nano などは backbone の
        # 出力が大きく、そのままだとメッシュが発散して fp16 があふれる）
        with torch.no_grad():
            xb256 = decode([ds[i] for i in tr[rng.choice(len(tr), 64, replace=False)]], dev)
            with torch.autocast("cuda", dtype=torch.float16):
                t_std = teacher.proj(teacher.backbone(to_input(xb256))[-1]).float().std()
                s_std = student.proj(student.backbone(to_input(xb256, a.input_size))[-1]).float().std()
            student.proj.weight.mul_(t_std / s_std)
        print(f"生徒の proj を {float(t_std / s_std):.3f} 倍（教師の std {float(t_std):.3f}）", flush=True)
    ema = EMA(student, a.ema)
    decay, no_decay = [], []
    for n, p in student.named_parameters():
        (no_decay if p.ndim <= 1 or n.endswith(".bias") else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda")
    steps_per_epoch = a.epoch_size // a.bs
    total = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))))

    step, ep0 = 0, 0
    ck = out / "last.pt"
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=False)
        student.load_state_dict(c["student"])
        ema.m.load_state_dict(c["ema"])
        opt.load_state_dict(c["opt"])
        scaler.load_state_dict(c["scaler"])
        sched.load_state_dict(c["sched"])
        step, ep0 = c["step"], c["epoch"]
        print(f"再開: epoch {ep0}, step {step}", flush=True)

    # 教師の出力の散らばり（損失の正規化）: 拡張なしの 20 バッチ
    stats_p = out / "teacher_stats.pt"
    if stats_p.exists():
        st = torch.load(stats_p)
    else:
        acc = {k: [] for k in ("va", "mesh", "pose", "bs")}
        for j in range(20):
            ids = tr[rng.choice(len(tr), a.bs, replace=False)]
            t = teacher_out(teacher, to_input(decode([ds[i] for i in ids], dev)))
            ok = finite_rows(t)
            if not ok.all():
                print(f"教師の出力の統計: 有限でない顔 {int((~ok).sum())} / {len(ok)} を外す", flush=True)
            t = {k: v[ok] for k, v in t.items()}
            acc["va"].append(t["va"])
            acc["mesh"].append(t["mesh"])
            acc["pose"].append(t["pose"])
            acc["bs"].append(t["blendshapes"])
        st = {"va": torch.cat(acc["va"]).std(0).clamp_min(1e-3), "pose": torch.cat(acc["pose"]).std(0).clamp_min(1e-3),
              "bs": torch.cat(acc["bs"]).std(0).clamp_min(1e-2),
              "mesh": torch.cat(acc["mesh"]).flatten(0, 1).std(0).clamp_min(1e-3)}
        torch.save(st, stats_p)
    st = {k: v.to(dev) for k, v in st.items()}
    print("教師の出力の標準偏差:", {k: [round(x, 4) for x in v.flatten()[:6].tolist()] for k, v in st.items()},
          flush=True)

    if ep0 == 0 and step == 0:
        r = evaluate(ema.m, teacher, bench, val_jpgs, dev)
        print("初期:", r, flush=True)
        log.write(json.dumps({"epoch": 0, "step": 0, **r}) + "\n")
        log.flush()

    t_fwd, s_fwd = teacher, student
    if a.compile:
        t_fwd = torch.compile(teacher, dynamic=False)
        s_fwd = torch.compile(student, dynamic=False)

    sampler = torch.utils.data.RandomSampler(tr, replacement=False, num_samples=steps_per_epoch * a.bs)
    for ep in range(ep0, a.epochs):
        dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, tr), batch_size=a.bs, sampler=sampler,
                                         num_workers=a.workers, collate_fn=collate, drop_last=True,
                                         persistent_workers=False, prefetch_factor=4)
        student.train()
        t0, run, n, skipped, n_bad_teacher = time.time(), {}, 0, 0, 0
        t_last = t0
        for jpgs in dl:
            x256 = augment(decode(jpgs, dev))
            x = to_input(x256)
            t = teacher_out(t_fwd, x)
            # 生徒は同じ拡張のチップを自分の入力の大きさに縮めて見る（教師は 224 のまま）
            xs = x if a.input_size == 224 else to_input(x256, a.input_size)
            with torch.autocast("cuda", dtype=torch.float16):
                s = s_fwd(xs, gaze_logits=True)
            ok = finite_rows(t)
            if not bool(ok.all()):
                n_bad_teacher += int((~ok).sum())
                s = {k: v[ok] for k, v in s.items()}
                t = {k: v[ok] for k, v in t.items()}
            L = losses(s, t, st)
            loss = sum(W[k] * v for k, v in L.items())
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                skipped += 1
                print(f"step {step}: 損失が有限でないので飛ばす（{skipped} 回目）"
                      + " ".join(f"{k} {float(v):.3g}" for k, v in L.items()), flush=True)
                if skipped > 50:
                    raise RuntimeError("損失が有限でないステップが多すぎる")
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(student.parameters(), 3.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(student, step)
            step += 1
            n += 1
            for k, v in L.items():
                run[k] = run.get(k, 0.0) + v.item()
            if step % a.log_every == 0:
                now = time.time()
                el, t_last = now - t_last, now
                print(f"ep {ep + 1} step {step} ({n}/{steps_per_epoch}) loss {loss.item():.4f} "
                      + " ".join(f"{k} {run[k] / n:.4f}" for k in run)
                      + f" gn {float(gn):.2f} lr {sched.get_last_lr()[0]:.2e} {a.log_every * a.bs / el:.0f} img/s", flush=True)
            if a.max_steps and step >= a.max_steps:
                break
        r = evaluate(ema.m, teacher, bench, val_jpgs, dev)
        rec = {"epoch": ep + 1, "step": step, "time_min": round((time.time() - t0) / 60, 1),
               "teacher_nonfinite": n_bad_teacher, "skipped_steps": skipped,
               **{f"loss_{k}": round(v / max(n, 1), 5) for k, v in run.items()}, **r}
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        torch.save({"student": student.state_dict(), "ema": ema.m.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "sched": sched.state_dict(), "step": step, "epoch": ep + 1}, ck)
        save_student(ema.m, out / f"student_ep{ep + 1:02d}.safetensors", scfg, rec)
        if a.max_steps and step >= a.max_steps:
            break


if __name__ == "__main__":
    main()
