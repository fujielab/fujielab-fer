"""顔の特徴の時系列のモデル（すべて因果的: 時刻 t の出力は t までの入力だけで決まる）。

- ``TDNNEncoder``: (3) 因果的な dilated 1D-CNN。25 Hz → 25 Hz、過去 約 5 秒を見る
- ``FaceCodec``: (4b) Mimi 型。25 Hz →（因果的な畳み込み・間引き）12.5 Hz → 因果的な Transformer → RVQ →
  因果的な Transformer →（2 倍に戻す）25 Hz の (1) を復元。トークン k は入力のフレーム 2k+1 までで決まり、
  フレーム 2k・2k+1 の復元に使う（遅れ 1 フレーム = 40 ms）
- ``FaceHubert``: (4a) HuBERT 型。隠したトークンの単位（k-means の番号）を当てる。因果版と双方向版
- ``SpeakerAdversary``: 窓の平均から話者を当てる識別器。勾配反転で、符号化の側は話者を当てられないように学習する

正規化はすべてその時刻の中だけ（LayerNorm）で、時間方向の統計を使わない（因果性を壊さない）。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


# ============================================================ 部品
class CausalConv1d(nn.Conv1d):
    """左だけを詰める 1 次元の畳み込み（[B,C,T] → [B,C',T/stride]）。"""

    def __init__(self, cin, cout, k, dilation=1, stride=1):
        super().__init__(cin, cout, k, stride=stride, dilation=dilation)
        # 出力 j の窓の最後が入力の stride·j + stride − 1 になるように（未来を見ず、長さはちょうど T/stride）
        self.left = (k - 1) * dilation - (stride - 1)

    def forward(self, x):
        return super().forward(F.pad(x, (self.left, 0)))


class ChanLN(nn.Module):
    """[B,C,T] の各時刻でチャネル方向に LayerNorm（因果的）。"""

    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class ResConv(nn.Module):
    def __init__(self, c, k=3, dilation=1, dropout=0.1):
        super().__init__()
        self.conv = CausalConv1d(c, c, k, dilation)
        self.norm = ChanLN(c)
        self.pw = nn.Conv1d(c, c, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.pw(F.gelu(self.norm(self.conv(x)))))


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class SpeakerAdversary(nn.Module):
    """[B,T,D]（valid [B,T]）→ 窓の平均 → 話者の logit。``lam`` > 0 なら勾配を反転して符号化の側へ返す、0 なら返さない、
    None ならそのまま返す（confusion の損失用）。"""

    def __init__(self, d, n_spk, hidden=512):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * d, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, n_spk))

    def forward(self, z, valid, lam=1.0):
        if lam is not None:
            z = GradReverse.apply(z, lam) if lam > 0 else z.detach()
        w = valid.float().unsqueeze(-1)
        n = w.sum(1).clamp_min(1.0)
        mu = (z * w).sum(1) / n
        sd = (((z - mu.unsqueeze(1)) ** 2) * w).sum(1).div(n).clamp_min(1e-6).sqrt()
        return self.mlp(torch.cat([mu, sd], -1))


# ============================================================ (3) 時間の符号化器
class TDNNEncoder(nn.Module):
    """因果的な dilated 1D-CNN。入力 [B,T,in_dim] → [B,T,out_dim]。受容野 = 1 + (k-1)·Σdilation フレーム。"""

    def __init__(self, in_dim=87, hidden=256, out_dim=128, k=3, dilations=(1, 2, 4, 8, 16, 1, 2, 4, 8, 16),
                 dropout=0.1):
        super().__init__()
        self.inp = nn.Conv1d(in_dim, hidden, 1)
        self.blocks = nn.Sequential(*[ResConv(hidden, k, d, dropout) for d in dilations])
        self.out = nn.Sequential(ChanLN(hidden), nn.Conv1d(hidden, out_dim, 1))
        self.receptive_field = 1 + (k - 1) * sum(dilations)

    def forward(self, x):
        return self.out(self.blocks(self.inp(x.transpose(1, 2)))).transpose(1, 2)


class APCHeads(nn.Module):
    """符号化の出力から、現在と未来（k フレーム先）の (1) を予測する頭（自己教師あり: 自己回帰的な予測符号化）。"""

    def __init__(self, d, out_dim, shifts=(0, 1, 2, 4, 8)):
        super().__init__()
        self.shifts = shifts
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, out_dim)) for _ in shifts])

    def loss(self, e, x, valid):
        """e [B,T,d]・x [B,T,D]（目標）・valid [B,T] → (損失, {shift: 損失})。"""
        tot, parts = 0.0, {}
        for k, h in zip(self.shifts, self.heads):
            p = h(e[:, :e.shape[1] - k])
            tgt, v = x[:, k:], valid[:, k:].float()
            l_ = ((p - tgt).abs().mean(-1) * v).sum() / v.sum().clamp_min(1.0)
            parts[k] = float(l_.detach())
            tot = tot + l_
        return tot / len(self.shifts), parts


# ============================================================ (4b) Mimi 型
class ResidualVQ(nn.Module):
    """残差のベクトル量子化（EMA でコードブックを更新、使われないコードは入力から取り直す）。

    学習のときは、使うコードブックの数を一様に 1〜n_q から選ぶ（quantizer dropout。後からビットレートを選べる）。
    """

    def __init__(self, dim, n_q=8, K=256, decay=0.99, eps=1e-5, threshold_dead=1.0):
        super().__init__()
        self.n_q, self.K, self.dim, self.decay, self.eps, self.th = n_q, K, dim, decay, eps, threshold_dead
        self.register_buffer("embed", torch.randn(n_q, K, dim) * 0.1)
        self.register_buffer("embed_avg", self.embed.clone())
        self.register_buffer("cluster_size", torch.ones(n_q, K))
        self.register_buffer("inited", torch.zeros(n_q, dtype=torch.bool))

    @torch.no_grad()
    def _init(self, q, x):
        idx = torch.randperm(x.shape[0], device=x.device)[: self.K]
        if len(idx) < self.K:
            idx = torch.randint(0, x.shape[0], (self.K,), device=x.device)
        self.embed[q] = x[idx]
        self.embed_avg[q] = x[idx]
        self.cluster_size[q] = 1.0
        self.inited[q] = True

    def forward(self, z, n_q: int | None = None, mask=None):
        """z [B,T,dim] → (量子化 [B,T,dim], codes [B,T,n_q], commitment の損失)。mask [B,T] は EMA の更新に使うフレーム。"""
        B, T, D = z.shape
        n_q = n_q or self.n_q
        flat = z.reshape(-1, D)
        m = None if mask is None else mask.reshape(-1)
        resid, out, codes, commit = flat, torch.zeros_like(flat), [], 0.0
        for q in range(n_q):
            if self.training and not bool(self.inited[q]):
                self._init(q, resid.detach() if m is None else resid.detach()[m])
            e = self.embed[q]
            d = resid.pow(2).sum(1, keepdim=True) - 2 * resid @ e.t() + e.pow(2).sum(1)[None]
            idx = d.argmin(1)
            qv = F.embedding(idx, e)
            if self.training:
                with torch.no_grad():
                    sel = resid.detach() if m is None else resid.detach()[m]
                    ii = idx if m is None else idx[m]
                    onehot = F.one_hot(ii, self.K).type(sel.dtype)
                    self.cluster_size[q].mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
                    self.embed_avg[q].mul_(self.decay).add_(onehot.t() @ sel, alpha=1 - self.decay)
                    n = self.cluster_size[q].sum()
                    cs = (self.cluster_size[q] + self.eps) / (n + self.K * self.eps) * n
                    self.embed[q].copy_(self.embed_avg[q] / cs.unsqueeze(1))
                    dead = self.cluster_size[q] < self.th
                    if dead.any() and len(sel) > 0:          # 使われないコードは入力のベクトルから取り直す
                        r = sel[torch.randint(0, len(sel), (int(dead.sum()),), device=sel.device)]
                        self.embed[q][dead] = r
                        self.embed_avg[q][dead] = r
                        self.cluster_size[q][dead] = 1.0
            commit = commit + F.mse_loss(resid, qv.detach())
            out = out + qv
            codes.append(idx)
            resid = resid - qv.detach()
        out = flat + (out - flat).detach()              # straight-through
        return out.view(B, T, D), torch.stack(codes, -1).view(B, T, n_q), commit / n_q

    def decode(self, codes):
        """codes [B,T,n] → [B,T,dim]。"""
        return sum(F.embedding(codes[..., q], self.embed[q]) for q in range(codes.shape[-1]))


class CausalTransformer(nn.Module):
    """因果的な Transformer（各トークンは過去 ``window`` 個まで見る。位置は ALiBi）。[B,T,d] → [B,T,d]。"""

    def __init__(self, d=256, layers=4, heads=4, ff=1024, window=64, dropout=0.1, causal=True):
        super().__init__()
        self.heads, self.window, self.causal = heads, window, causal
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d, heads, ff, dropout, activation="gelu",
                                                                batch_first=True, norm_first=True)
                                     for _ in range(layers)])
        slopes = torch.tensor([2 ** (-8 * (i + 1) / heads) for i in range(heads)])
        self.register_buffer("slopes", slopes, persistent=False)
        self.norm = nn.LayerNorm(d)

    def _mask(self, T, device):
        i = torch.arange(T, device=device)
        dist = i[:, None] - i[None, :]                                   # 何トークン前か
        if not self.causal:                                              # 双方向（前後 window 個まで）
            dist = dist.abs()
        allowed = (dist >= 0) & (dist < self.window)
        bias = -self.slopes.to(device)[:, None, None] * dist.clamp_min(0)[None].float()
        bias = bias.masked_fill(~allowed[None], float("-inf"))
        return bias                                                       # [heads,T,T]

    def forward(self, x, return_layers: bool = False):
        """``return_layers``: 各層の出力のリストも返す（HuBERT の 2 回目の目標のクラスタリング用）。"""
        B, T, _ = x.shape
        mask = self._mask(T, x.device).repeat(B, 1, 1)                   # [B*heads,T,T]
        hs = []
        # 推論（eval・autocast なし）の「速い経路」は、頭ごとのマスク [B*heads,T,T]（ALiBi）を正しく扱わない
        # （PyTorch 2.8〜2.14 で確認。復元の相関が 0.76 → 0.59 に落ちる）ので、ここでは切る
        fast = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            for layer in self.layers:
                x = layer(x, src_mask=mask)
                hs.append(x)
        finally:
            torch.backends.mha.set_fastpath_enabled(fast)
        return (self.norm(x), hs) if return_layers else self.norm(x)


class FaceCodec(nn.Module):
    """(4b) Mimi 型のトークナイザ。入力 [B,T,in_dim]（25 Hz、T は偶数）→ codes [B,T/2,n_q]（12.5 Hz）→ 復元 [B,T,out_dim]。"""

    def __init__(self, in_dim=87, out_dim=86, d=256, latent=128, n_q=8, K=256, enc_layers=4, dec_layers=4,
                 window=64, dropout=0.1):
        super().__init__()
        self.inp = nn.Conv1d(in_dim, d, 1)
        self.enc_conv = nn.Sequential(ResConv(d, 3, 1, dropout), ResConv(d, 3, 2, dropout), ResConv(d, 3, 4, dropout))
        self.down = CausalConv1d(d, d, 4, stride=2)                     # 25 → 12.5 Hz（トークン k はフレーム 2k+1 まで）
        self.enc_tf = CausalTransformer(d, enc_layers, 4, 4 * d, window, dropout)
        self.to_lat = nn.Linear(d, latent)
        self.rvq = ResidualVQ(latent, n_q, K)
        self.from_lat = nn.Linear(latent, d)
        self.dec_tf = CausalTransformer(d, dec_layers, 4, 4 * d, window, dropout)
        self.up = nn.Linear(d, 2 * d)                                    # 1 トークン → 2 フレーム
        self.dec_conv = nn.Sequential(ResConv(d, 3, 1, dropout), ResConv(d, 3, 2, dropout), ResConv(d, 3, 4, dropout))
        self.out = nn.Sequential(ChanLN(d), nn.Conv1d(d, out_dim, 1))
        self.n_q = n_q

    def encode_latent(self, x):
        h = self.enc_conv(self.inp(x.transpose(1, 2)))
        h = self.down(h).transpose(1, 2)                                 # [B,T/2,d]
        return self.to_lat(self.enc_tf(h))

    def decode_latent(self, q):
        h = self.dec_tf(self.from_lat(q))                                # [B,T/2,d]
        B, Tq, d = h.shape
        h = self.up(h).view(B, Tq, 2, d).reshape(B, 2 * Tq, d).transpose(1, 2)
        return self.out(self.dec_conv(h)).transpose(1, 2)

    def forward(self, x, n_q=None, mask_tok=None):
        z = self.encode_latent(x)
        with torch.autocast(z.device.type, enabled=False):          # 量子化は fp32（コードブックの EMA の更新も）
            q, codes, commit = self.rvq(z.float(), n_q, mask_tok)
        return self.decode_latent(q), codes, commit, q

    @torch.no_grad()
    def encode(self, x, n_q=None):
        return self.rvq(self.encode_latent(x).float(), n_q)[1]

    @torch.no_grad()
    def decode(self, codes):
        return self.decode_latent(self.rvq.decode(codes))


# ============================================================ (4a) HuBERT 型
class FaceHubert(nn.Module):
    """(4a) HuBERT 型の自己教師あり学習。入力 [B,T,in_dim]（25 Hz、T は偶数）→ 特徴 [B,T/2,d]（12.5 Hz）。

    入力のトークンの区間の一部を学習する埋め込み（``mask_emb``）に置き換え、そこの「単位」（k-means のクラスタの番号。
    1 回目は (1) の 2 フレーム分、2 回目は 1 回目のモデルの中間層）を当てる。``causal`` なら各トークン k はフレーム 2k+1
    まで（遅れ 1 フレーム）しか見ない（隠したところを過去だけから当てる、予測符号化に近い）。前の段は 1×1 と 2 フレームの
    畳み込みだけにし、隠した区間の情報が畳み込みで隣のトークンに漏れるのを小さくする。
    """

    def __init__(self, in_dim=87, d=256, layers=6, n_units=256, causal=True, window=64, dropout=0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv1d(in_dim, d, 1), nn.GELU())
        self.down = CausalConv1d(d, d, 4, stride=2)                      # 25 → 12.5 Hz
        self.mask_emb = nn.Parameter(torch.randn(d) * 0.02)
        self.tf = CausalTransformer(d, layers, 4, 4 * d, window, dropout, causal=causal)
        self.head = nn.Linear(d, n_units)
        self.causal = causal

    def frontend(self, x):
        return self.down(self.inp(x.transpose(1, 2))).transpose(1, 2)    # [B,T/2,d]

    def forward(self, x, mask=None, return_layers: bool = False):
        """mask [B,T/2]（True = 隠す）→ logits [B,T/2,n_units]（と、最終層の特徴・各層の出力）。"""
        h = self.frontend(x)
        if mask is not None:
            h = torch.where(mask.unsqueeze(-1), self.mask_emb.to(h.dtype), h)
        z, hs = self.tf(h, return_layers=True)
        return (self.head(z), z, hs) if return_layers else (self.head(z), z)

    @torch.no_grad()
    def features(self, x, layer: int | None = None):
        """隠さずに通した特徴（``layer`` 番目の層の出力、None なら最終層）[B,T/2,d]。"""
        _, z, hs = self.forward(x, return_layers=True)
        return z if layer is None else hs[layer - 1]


def span_mask(B, T, p=0.08, span=5, device="cpu", gen=None):
    """HuBERT 式の区間の隠し方: 各トークンを確率 ``p`` で区間の始まりにし、そこから ``span`` 個を隠す（重なってよい）。"""
    start = torch.rand(B, T, device=device, generator=gen) < p
    m = torch.zeros(B, T + span, dtype=torch.bool, device=device)
    for k in range(span):
        m[:, k:k + T] |= start
    return m[:, :T]


def causality_check(model, in_dim, T=64, t_cut=40, fn=None):
    """t_cut 以降の入力を変えても、t_cut より前の出力が変わらないことを確かめる（因果性のテスト）。"""
    model.eval()
    fn = fn or (lambda x: model(x))
    x = torch.randn(1, T, in_dim)
    y = x.clone()
    y[:, t_cut:] = torch.randn_like(y[:, t_cut:])
    a, b = fn(x), fn(y)
    return float((a[:, :t_cut - 2] - b[:, :t_cut - 2]).abs().max().detach())
