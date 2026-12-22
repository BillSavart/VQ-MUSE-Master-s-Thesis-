"""Continuous residual editor (12-11).

Why: the multi-scale residual tokens are not stable under small time shifts (the same motion started 2 frames later
keeps 16% of its finest tokens), so a token editor cannot "keep A and change a little"; the continuous latents are
stable (cosine 0.98 before quantization, 0.90 after). This editor works on the VQ-VAE's continuous latent (f_hat, what
the decoder reads, T/4 steps of 512):

    z_out = z_src + scale * delta,   delta ~ rectified flow conditioned on z_src and the instruction (T5 tokens)

z_src is A's latent on the output timeline (A resampled linearly to the output length, as VQ-MUSE's source canvas).
Trained on targets in A's timing where available (dataset/target_warp.py), the delta is near zero wherever the
instruction leaves the motion alone. Classifier-free guidance on the text.

Warp head (12-12, optional: warp_layers > 0). Two takes of the same action are not in step, and a timing edit ("faster",
"pause first") is a change of timing, which a residual on a uniformly stretched A expresses badly. With the warp head
the editor first predicts where to read A for every output step (a monotone map from the output timeline to A's,
trained on DTW matches of A and B), samples A there, and only then predicts the residual:

    pos = warp(z_A stretched uniformly, instruction);  z_src = A read at pos;  z_out = z_src + scale * delta

The target is B on its own timeline. In training the residual sees A read along the DTW match (teacher forcing), so
the parts the instruction leaves alone line up with B and the residual stays small; the warp head learns the timing.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def encode_latent(vq, x, lengths, mode="quant"):
    """(N, T, 263) normalized motion -> (N, T / 4, C): the latent the editor works in.
    quant  the VQ's quantized latent (the codes of every scale summed), as every editor so far
    cont   the encoder output before quantization, for a VQ fine-tuned to decode it (train_vq_finetune.py --mode
           cont / cont-decoder; set vq_latent: cont in the config). Padding steps are masked by the callers."""
    if mode == "cont":
        return vq.encoder(vq.preprocess(x), lengths.clone()).transpose(1, 2)
    if mode != "quant":
        raise ValueError(f"vq_latent must be quant or cont, not {mode}")
    return vq.encode(x, lengths.clone())[1].transpose(1, 2)


def resample_latent(z, n_out):
    """z (N, T, C) -> (N, n_out, C) by linear interpolation in time (per sample when n_out is a list)."""
    if isinstance(n_out, int):
        return F.interpolate(z.transpose(1, 2), size=n_out, mode="linear", align_corners=False).transpose(1, 2)
    raise TypeError("use resample_batch for per-sample lengths")


def resample_batch(z, src_len, out_len, pad_to):
    """z (N, T, C) with valid lengths src_len -> (N, pad_to, C) where sample k holds its first src_len[k] steps
    stretched to out_len[k] steps (zeros after)."""
    out = z.new_zeros(z.shape[0], pad_to, z.shape[2])
    for k in range(z.shape[0]):
        s, o = int(src_len[k]), int(out_len[k])
        if s == o:
            out[k, :o] = z[k, :s]
        else:
            out[k, :o] = resample_latent(z[k:k + 1, :s], o)[0]
    return out



def sample_at(z, pos, src_len):
    """z (N, T, C), pos (N, T') fractional positions in A's steps -> (N, T', C), linear interpolation (clamped to
    each sample's [0, src_len - 1])."""
    hi = (src_len.to(pos.device) - 1).clamp(min=0)
    p = torch.minimum(pos.clamp(min=0), hi[:, None].to(pos.dtype))
    i0 = p.floor().long()
    i1 = torch.minimum(i0 + 1, hi[:, None])
    f = (p - i0.to(p.dtype)).unsqueeze(-1).to(z.dtype)
    c = z.shape[-1]
    g0 = torch.gather(z, 1, i0.unsqueeze(-1).expand(-1, -1, c))
    g1 = torch.gather(z, 1, i1.unsqueeze(-1).expand(-1, -1, c))
    return g0 * (1 - f) + g1 * f


def linear_positions(src_len, out_len, T):
    """Uniform stretch with both ends fixed: output step j of out_len reads A at j (src_len - 1) / (out_len - 1)."""
    j = torch.arange(T, device=src_len.device, dtype=torch.float32)[None]
    s = (src_len - 1).clamp(min=0).float()[:, None]
    o = (out_len - 1).clamp(min=1).float()[:, None]
    return (j * s / o).minimum(s)


def warp_from_logits(u, mask, src_len):
    """Per-step logits (N, T) -> monotone positions in A's steps from 0 (first step) to src_len - 1 (last valid step):
    softmax increments, cumulated. Zero logits give the uniform stretch (linear_positions)."""
    u = u.float().masked_fill(mask <= 0, float("-inf"))
    p = torch.softmax(u, -1).nan_to_num(0.0)
    c = p.cumsum(-1)
    p0 = p[:, :1]
    frac = ((c - p0) / (1 - p0).clamp(min=1e-6)).clamp(0, 1)
    return frac * (src_len - 1).clamp(min=0).float()[:, None] * mask

def rope(x, pos):
    """Rotary position embedding on the last dim of x (N, H, T, D) at positions pos (T,)."""
    d = x.shape[-1] // 2
    freq = 1.0 / (10000 ** (torch.arange(d, device=x.device, dtype=torch.float32) / d))
    ang = pos.float()[:, None] * freq[None]
    cos, sin = ang.cos()[None, None], ang.sin()[None, None]
    x1, x2 = x[..., :d].float(), x[..., d:].float()
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).type_as(x)


def timestep_embedding(t, dim):
    half = dim // 2
    freq = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    ang = 1000 * t.float()[:, None] * freq[None]
    return torch.cat([ang.cos(), ang.sin()], -1)


class Block(nn.Module):
    """Self attention (RoPE) + cross attention to the text + feed-forward, each with adaLN-zero from the time step.
    qk_norm: queries and keys of the self attention are scaled to unit size per head (times one learned gain per channel),
    so that its scores stay bounded however large the qkv weight or the scales in front of it become."""

    def __init__(self, d, heads, ff, dropout, qk_norm=False):
        super().__init__()
        self.heads = heads
        self.gain_q, self.gain_k = (nn.Parameter(torch.ones(heads, 1, d // heads)) if qk_norm else None for _ in range(2))
        self.n1, self.n2, self.n3 = (nn.LayerNorm(d, elementwise_affine=False) for _ in range(3))
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.q2 = nn.Linear(d, d)
        self.kv2 = nn.Linear(d, 2 * d)
        self.proj2 = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.ada = nn.Linear(d, 9 * d)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)
        self.drop = nn.Dropout(dropout)
        self.p = dropout

    def _split(self, x):
        n, t, d = x.shape
        return x.view(n, t, self.heads, d // self.heads).transpose(1, 2)

    @staticmethod
    def _unit(x, gain):
        y = x.float()
        return (y * (y ** 2).mean(-1, keepdim=True).add(1e-6).rsqrt() * gain).type_as(x)

    def forward(self, x, temb, pos, key_mask, text, text_mask):
        s1, b1, g1, s2, b2, g2, s3, b3, g3 = self.ada(temb)[:, None].chunk(9, -1)
        h = self.n1(x) * (1 + s1) + b1
        q, k, v = (self._split(u) for u in self.qkv(h).chunk(3, -1))
        if self.gain_q is not None:
            q, k = self._unit(q, self.gain_q), self._unit(k, self.gain_k)
        q, k = rope(q, pos), rope(k, pos)
        # 12-12: bool, so padded steps are hidden (a float 0/1 mask would only be added to the scores)
        # a mask (N, T, T) says for each step which steps it may read
        see = key_mask.bool()[:, None, None, :] if key_mask.dim() == 2 else key_mask.bool()[:, None]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=see, dropout_p=self.p if self.training else 0.0)
        x = x + g1 * self.drop(self.proj(a.transpose(1, 2).reshape(x.shape)))
        h = self.n2(x) * (1 + s2) + b2
        q = self._split(self.q2(h))
        k, v = (self._split(u) for u in self.kv2(text).chunk(2, -1))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=text_mask.bool()[:, None, None, :],
                                           dropout_p=self.p if self.training else 0.0)
        x = x + g2 * self.drop(self.proj2(a.transpose(1, 2).reshape(x.shape)))
        h = self.n3(x) * (1 + s3) + b3
        return x + g3 * self.ff(h)



class WarpHead(nn.Module):
    """Where to read A for every output step: transformer over A stretched uniformly to the output length, with cross
    attention to the instruction; one logit per step (zero-initialized, so it starts as the uniform stretch)."""

    def __init__(self, latent_dim, d_model, layers, heads, ff, dropout):
        super().__init__()
        self.in_proj = nn.Linear(latent_dim, d_model)
        self.cond = nn.Parameter(torch.zeros(1, d_model))
        self.blocks = nn.ModuleList(Block(d_model, heads, ff, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.out = nn.Linear(d_model, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z_lin, text, text_mask, len_mask):
        h = self.in_proj(z_lin)
        temb = self.cond.expand(h.shape[0], -1)
        pos = torch.arange(h.shape[1], device=h.device)
        key = len_mask.bool()
        for blk in self.blocks:
            h = blk(h, temb, pos, key, text, text_mask)
        return self.out(self.norm(h)).squeeze(-1)

class ContEditor(nn.Module):
    def __init__(self, latent_dim=512, d_model=512, layers=8, heads=8, ff=2048, text_dim=1024, dropout=0.1,
                 text_drop=0.1, warp_layers=0, mask_layers=0, delta_dims=0):
        super().__init__()
        self.warp = WarpHead(latent_dim, d_model, warp_layers, heads, ff, dropout) if warp_layers > 0 else None
        # 12-14 where the edit happens: one logit per output step (same small transformer as the warp head)
        self.mask_head = WarpHead(latent_dim, d_model, mask_layers, heads, ff, dropout) if mask_layers > 0 else None
        self.latent_dim, self.text_drop = latent_dim, text_drop
        self.delta_dims = int(delta_dims)
        dx = self.delta_dims or latent_dim  # channels of the flow variable
        self.in_proj = nn.Linear(dx + latent_dim, d_model)
        self.t_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.text_proj = nn.Linear(text_dim, d_model)
        self.null_text = nn.Parameter(torch.zeros(1, 1, d_model))
        self.blocks = nn.ModuleList(Block(d_model, heads, ff, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.out = nn.Linear(d_model, dx)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # data statistics (set once from training data, saved with the weights)
        self.register_buffer("z_scale", torch.ones(1))
        self.register_buffer("delta_scale", torch.ones(1))
        if self.delta_dims:
            # 12-16: the flow runs in the leading principal directions of the training edits, each at unit variance.
            # With one scalar std over 512 channels, 90 % of the edit variance sat in 56 directions (mostly the root's,
            # whose features the data's std weights 25x) and the rest of the loss was noise bookkeeping.
            self.register_buffer("delta_basis", torch.eye(latent_dim)[:, :self.delta_dims].clone())
            self.register_buffer("delta_dir_std", torch.ones(self.delta_dims))

    def set_delta_basis(self, d):
        """Fit the directions on training edits d (M, latent_dim); returns the share of their energy that is kept."""
        d = d.double()
        lam, w = torch.linalg.eigh(d.T @ d / len(d))
        lam, w = lam.flip(0).clamp(min=0), w.flip(1)
        k = self.delta_dims
        self.delta_basis.copy_(w[:, :k].float())
        self.delta_dir_std.copy_(lam[:k].sqrt().clamp(min=1e-4).float())
        return float(lam[:k].sum() / lam.sum())

    def to_x(self, delta):
        """Latent change -> the flow's clean variable x1."""
        if not self.delta_dims:
            return delta / self.delta_scale
        with torch.autocast(delta.device.type, enabled=False):  # the target must not be rounded to bf16
            return (delta.float() @ self.delta_basis) / self.delta_dir_std

    def to_delta(self, x):
        if not self.delta_dims:
            return self.delta_scale * x
        with torch.autocast(x.device.type, enabled=False):
            return (x.float() * self.delta_dir_std) @ self.delta_basis.T

    def encode_text(self, text_tok, text_mask, drop=None):
        """T5 tokens (N, L, text_dim), mask (N, L) -> (N, L', d), mask; drop (N,) bool -> the null text."""
        t = self.text_proj(text_tok)
        m = text_mask.bool()
        if drop is not None and bool(drop.any()):
            null = self.null_text.expand(t.shape[0], 1, -1)
            t = torch.cat([t, null], 1)
            m = torch.cat([m & ~drop[:, None], drop[:, None]], 1)
        return t, m

    def velocity(self, x_t, z_src, t, text, text_mask, len_mask):
        h = self.in_proj(torch.cat([x_t, z_src / self.z_scale], -1))
        temb = self.t_mlp(timestep_embedding(t, h.shape[-1]))
        pos = torch.arange(h.shape[1], device=h.device)
        for blk in self.blocks:
            h = blk(h, temb, pos, len_mask, text, text_mask)
        return self.out(self.norm(h))

    @staticmethod
    def size_weight(x1, len_mask, power, floor=0.25):
        """12-16 per-item weights r^-power, r = RMS of the normalized delta x1 over the item's valid steps (the whole
        training set has r around 1), r clamped at floor, scaled so the step-weighted mean over the batch is 1. The
        plain loss pays for a wrong direction with r^2, so small edits hardly count; power 2 makes it the relative
        error. Items without any change (recon items, r = 0) keep the batch's mean weight."""
        m = len_mask.float()
        steps = m.sum(1)
        r = (((x1.float() ** 2).mean(-1) * m).sum(1) / steps.clamp(min=1)).sqrt()
        edit = (r > 1e-3) & (steps > 0)
        w = torch.where(edit, r.clamp(min=floor) ** -power, torch.zeros_like(r))
        mean = (w * steps).sum() / (edit * steps).sum().clamp(min=1)
        return torch.where(edit, w / mean.clamp(min=1e-8), torch.ones_like(r))

    def loss(self, z_src, z_tgt, text_tok, text_mask, len_mask, size_power=0.0, t_dist="logit"):
        """Rectified flow on delta = (z_tgt - z_src) / delta_scale; mean squared error over valid steps.
        size_power > 0: weighted per item by size_weight. t_dist (t = 0 is pure noise): logit = logit-normal, only 1.4 %
        of the draws below 0.1, where sampling starts and the instruction decides the edit; uniform = U(0, 1)."""
        n = z_src.shape[0]
        x1 = self.to_x(z_tgt - z_src)
        x0 = torch.randn_like(x1)
        if t_dist == "uniform":
            t = torch.rand(n, device=x1.device)
        else:
            t = torch.sigmoid(torch.randn(n, device=x1.device))  # logit-normal time steps
        x_t = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        drop = torch.rand(n, device=x1.device) < self.text_drop
        text, tmask = self.encode_text(text_tok, text_mask, drop)
        v = self.velocity(x_t, z_src, t, text, tmask, len_mask)
        err = ((v - (x1 - x0)) ** 2).mean(-1)
        if size_power > 0:
            err = err * self.size_weight(x1, len_mask, size_power)[:, None]
        return (err * len_mask).sum() / len_mask.sum().clamp(min=1)

    def contrast_loss(self, z_src, z_tgt, text_tok, text_mask, len_mask, copy_tok, copy_mask, t_max=0.2, frac=0.5):
        """Instruction contrast (EditAnimate, arXiv 2612.15464). A random `frac` of the items and their no-edit twins
        (same A, delta 0, one of the keep-unchanged instructions the recon items use: copy_tok (K, L, D) T5
        features, copy_mask (K, L); the null text keeps its meaning, any edit, for guidance) are denoised from one shared input x_t = t * x1 / 2 + (1 - t) * eps at a
        high noise level, t ~ U(0, t_max) (t = 0 is pure noise). Returns (fm, ic): the flow-matching loss of both
        at that input, with targets (Y - x_t) / (1 - t), and |(f_edit - f_copy) - x1 / (1 - t)|^2. The target of ic
        is the requested change itself, free of noise; everything that does not depend on the instruction cancels
        in f_edit - f_copy, so only following the instruction lowers it (against the reference shortcut, where the
        instruction is a small share of the plain loss)."""
        sel = torch.rand(z_src.shape[0], device=z_src.device) < frac
        if not bool(sel.any()):
            zero = z_src.sum() * 0
            return zero, zero
        z_src, z_tgt, text_tok, text_mask, len_mask = (x[sel] for x in (z_src, z_tgt, text_tok, text_mask, len_mask))
        m = z_src.shape[0]
        x1 = self.to_x(z_tgt - z_src)
        t = torch.rand(m, device=x1.device) * t_max
        tt = t[:, None, None]
        x_t = tt * (0.5 * x1) + (1 - tt) * torch.randn_like(x1)
        v_edit, v_copy = (x1 - x_t) / (1 - tt), -x_t / (1 - tt)
        text, tmask = self.encode_text(text_tok, text_mask)
        f_edit = self.velocity(x_t, z_src, t, text, tmask, len_mask)
        k = torch.randint(copy_tok.shape[0], (m,), device=x1.device)
        copy, cmask = self.encode_text(copy_tok[k], copy_mask[k])
        f_copy = self.velocity(x_t, z_src, t, copy, cmask, len_mask)
        den = len_mask.sum().clamp(min=1)
        fm = (((f_edit - v_edit) ** 2 + (f_copy - v_copy) ** 2).mean(-1) / 2 * len_mask).sum() / den
        ic = ((((f_edit - f_copy) - (v_edit - v_copy)) ** 2).mean(-1) * len_mask).sum() / den
        return fm, ic

    def pair_loss(self, z_src, z_tgt, text_tok, text_mask, neg_tok, neg_mask, len_mask, tau=0.1):
        """12-15 caption pair loss (MinPair, arXiv 2611.32549, eqs. 3-4) with same-source negatives: the instruction
        of another edit of the same A (BONES-SEED records several real edits of one take). The same noisy copy of the
        item's own change, x_t = t * x1 + (1 - t) * eps, is denoised under its instruction and under the other one;
        z = (e+ - e-) / (tau * sg[e+]) with e the per-item flow-matching error, loss log(1 + exp z). Only the words
        differ, so the model must read which edit is asked for (12-15 diagnostic: the instruction removes only 2-9 %
        of the error of the null text, i.e. of "any edit of this A"). All rows are the selected items; t ~ U(0, 1),
        steps above 0.95 kept with probability 0.2 (as MinPair)."""
        n = z_src.shape[0]
        dev = z_src.device
        t = torch.rand(n, device=dev)
        keep = (t < 0.95) | (torch.rand(n, device=dev) < 0.2)
        if not bool(keep.any()):
            return z_src.sum() * 0
        z_src, z_tgt, text_tok, text_mask, neg_tok, neg_mask, len_mask, t = (
            x[keep] for x in (z_src, z_tgt, text_tok, text_mask, neg_tok, neg_mask, len_mask, t))
        x1 = self.to_x(z_tgt - z_src)
        x0 = torch.randn_like(x1)
        tt = t[:, None, None]
        x_t = (1 - tt) * x0 + tt * x1
        v_star = x1 - x0
        lm = len_mask.float()
        den = lm.sum(1).clamp(min=1)
        errs = []
        for tok, msk in ((text_tok, text_mask), (neg_tok, neg_mask)):
            text, tmask = self.encode_text(tok, msk)
            f = self.velocity(x_t, z_src, t, text, tmask, len_mask)
            errs.append((((f - v_star) ** 2).mean(-1) * lm).sum(1) / den)
        e_pos, e_neg = errs
        z = (e_pos - e_neg) / (tau * e_pos.detach().clamp(min=1e-8))
        return F.softplus(z).mean()

    @torch.no_grad()
    def sample(self, z_src, text_tok, text_mask, len_mask, steps=10, cfg_scale=2.0, generator=None):
        """Euler steps from noise; returns z_src + delta_scale * delta (zeros past each length)."""
        n = z_src.shape[0]
        x = torch.randn((*z_src.shape[:-1], self.delta_dims or self.latent_dim), device=z_src.device, generator=generator)
        text_c, mask_c = self.encode_text(text_tok, text_mask, torch.zeros(n, dtype=torch.bool, device=x.device))
        text_u, mask_u = self.encode_text(text_tok, text_mask, torch.ones(n, dtype=torch.bool, device=x.device))
        for i in range(steps):
            t = torch.full((n,), i / steps, device=x.device)
            v_c = self.velocity(x, z_src, t, text_c, mask_c, len_mask)
            if cfg_scale != 1.0:
                v_u = self.velocity(x, z_src, t, text_u, mask_u, len_mask)
                v_c = v_u + cfg_scale * (v_c - v_u)
            x = x + v_c / steps
        return (z_src + self.to_delta(x)) * len_mask[..., None]

    def warp_positions(self, z_a, src_len, out_len, text_tok, text_mask, len_mask):
        """Predicted positions in A's latent steps (N, T) for each output step; z_a (N, Ta, C) is A on its own timeline."""
        T = len_mask.shape[1]
        z_lin = sample_at(z_a, linear_positions(src_len, out_len, T), src_len) * len_mask[..., None]
        text, tmask = self.encode_text(text_tok, text_mask)
        return warp_from_logits(self.warp(z_lin / self.z_scale, text, tmask, len_mask), len_mask, src_len)

    def warp_loss(self, z_a, src_len, out_len, pos_true, has_w, text_tok, text_mask, len_mask):
        """Mean |predicted - DTW position| / (src_len - 1) over the valid steps of items with a DTW match."""
        pos = self.warp_positions(z_a, src_len, out_len, text_tok, text_mask, len_mask)
        w = len_mask * has_w.float()[:, None]
        err = (pos - pos_true).abs() / (src_len - 1).clamp(min=1).float()[:, None]
        return (err * w).sum() / w.sum().clamp(min=1)

    def mask_logits(self, z_src, text_tok, text_mask, len_mask):
        """Where B departs from A: one logit per output step, from A read along the timing (z_src) and the
        instruction. Used at inference to put A back where the logit is low."""
        text, tmask = self.encode_text(text_tok, text_mask)
        return self.mask_head(z_src / self.z_scale, text, tmask, len_mask)

    def mask_loss(self, z_src, z_tgt, text_tok, text_mask, len_mask, thr=0.2, dilate=1):
        """Binary cross entropy against the steps where B departs from A on B's timeline: the per-step latent
        distance |z_tgt - z_src|, min-max normalized within each motion, above thr, dilated by `dilate` steps (as
        region_oracle.py marks the edit region in joint space)."""
        with torch.no_grad():
            d = (z_tgt - z_src).float().norm(dim=-1)
            valid = len_mask.bool()
            lo = torch.where(valid, d, torch.full_like(d, float("inf"))).amin(1, keepdim=True)
            hi = torch.where(valid, d, torch.zeros_like(d)).amax(1, keepdim=True)
            target = (((d - lo) / (hi - lo).clamp(min=1e-6)) > thr).float()
            if dilate > 0:
                target = F.max_pool1d(target[:, None], 2 * dilate + 1, stride=1, padding=dilate)[:, 0]
        logit = self.mask_logits(z_src, text_tok, text_mask, len_mask).float()
        bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
        return (bce * len_mask).sum() / len_mask.sum().clamp(min=1)

    @torch.no_grad()
    def sample_safe(self, z_src, text_tok, text_mask, len_mask, steps=10, w=2.0, t0=0.0, t1=1.0):
        """12-15 SAFE (UniMoFlow, arXiv 2608.09143; after FlowEdit): start from A (change 0); at each nominal time
        t_k = k / steps in [t0, t1) re-noise the current change, z = t_k * y + (1 - t_k) * eps, and move only along
        the instruction's part of the velocity, y += w * (v_text - v_null) / steps. The null text here is "any edit
        of this A", so the generic change every edit of A shares is left out. Returns z_src + delta_scale * y."""
        n = z_src.shape[0]
        text_c, mask_c = self.encode_text(text_tok, text_mask, torch.zeros(n, dtype=torch.bool, device=z_src.device))
        text_u, mask_u = self.encode_text(text_tok, text_mask, torch.ones(n, dtype=torch.bool, device=z_src.device))
        y = torch.zeros((*z_src.shape[:-1], self.delta_dims or self.latent_dim), device=z_src.device)
        for k in range(steps):
            tk = k / steps
            if not t0 <= tk < t1:
                continue
            t = torch.full((n,), tk, device=z_src.device)
            z = tk * y + (1 - tk) * torch.randn_like(y)
            v_c = self.velocity(z, z_src, t, text_c, mask_c, len_mask)
            v_u = self.velocity(z, z_src, t, text_u, mask_u, len_mask)
            y = y + w * (v_c - v_u) / steps
        return (z_src + self.to_delta(y)) * len_mask[..., None]

    @torch.no_grad()
    def read_warped(self, z_a, src_len, out_len, text_tok, text_mask, len_mask, warp_gamma=1.0):
        """A read along the predicted warp, as in sample_warped, without sampling a change."""
        T = len_mask.shape[1]
        lin = linear_positions(src_len, out_len, T)
        pos = lin
        if self.warp is not None and warp_gamma != 0:
            pos = lin + warp_gamma * (self.warp_positions(z_a, src_len, out_len, text_tok, text_mask, len_mask) - lin)
            pos = torch.cummax(pos, -1).values
        return sample_at(z_a, pos, src_len) * len_mask[..., None]

    @torch.no_grad()
    def sample_warped(self, z_a, src_len, out_len, text_tok, text_mask, len_mask, steps=10, cfg_scale=2.0,
                      warp_gamma=1.0, generator=None):
        """Read A along the predicted warp (warp_gamma scales its departure from the uniform stretch; 0 = uniform),
        then sample the residual. Returns (z_src, z_out)."""
        T = len_mask.shape[1]
        lin = linear_positions(src_len, out_len, T)
        pos = lin
        if self.warp is not None and warp_gamma != 0:
            pos = lin + warp_gamma * (self.warp_positions(z_a, src_len, out_len, text_tok, text_mask, len_mask) - lin)
            pos = torch.cummax(pos, -1).values
        z_src = sample_at(z_a, pos, src_len) * len_mask[..., None]
        return z_src, self.sample(z_src, text_tok, text_mask, len_mask, steps=steps, cfg_scale=cfg_scale,
                                  generator=generator)
