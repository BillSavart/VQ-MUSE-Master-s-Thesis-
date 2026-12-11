"""Continuous residual editor (12-11).

Why: the multi-scale residual tokens are not stable under small time shifts (the same motion started 2 frames later
keeps 16% of its finest tokens), so a token editor cannot "keep A and change a little"; the continuous latents are
stable (cosine 0.98 before quantization, 0.90 after). This editor works on the VQ-VAE's continuous latent (f_hat, what
the decoder reads, T/4 steps of 512):

    z_out = z_src + scale * delta,   delta ~ rectified flow conditioned on z_src and the instruction (T5 tokens)

z_src is A's latent on the output timeline (A resampled linearly to the output length, as VQ-MUSE's source canvas).
Trained on targets in A's timing where available (dataset/target_warp.py), the delta is near zero wherever the
instruction leaves the motion alone. Classifier-free guidance on the text.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    """Self attention (RoPE) + cross attention to the text + feed-forward, each with adaLN-zero from the time step."""

    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.heads = heads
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

    def forward(self, x, temb, pos, key_mask, text, text_mask):
        s1, b1, g1, s2, b2, g2, s3, b3, g3 = self.ada(temb)[:, None].chunk(9, -1)
        h = self.n1(x) * (1 + s1) + b1
        q, k, v = (self._split(u) for u in self.qkv(h).chunk(3, -1))
        q, k = rope(q, pos), rope(k, pos)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask[:, None, None, :],
                                           dropout_p=self.p if self.training else 0.0)
        x = x + g1 * self.drop(self.proj(a.transpose(1, 2).reshape(x.shape)))
        h = self.n2(x) * (1 + s2) + b2
        q = self._split(self.q2(h))
        k, v = (self._split(u) for u in self.kv2(text).chunk(2, -1))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=text_mask[:, None, None, :],
                                           dropout_p=self.p if self.training else 0.0)
        x = x + g2 * self.drop(self.proj2(a.transpose(1, 2).reshape(x.shape)))
        h = self.n3(x) * (1 + s3) + b3
        return x + g3 * self.ff(h)


class ContEditor(nn.Module):
    def __init__(self, latent_dim=512, d_model=512, layers=8, heads=8, ff=2048, text_dim=1024, dropout=0.1,
                 text_drop=0.1):
        super().__init__()
        self.latent_dim, self.text_drop = latent_dim, text_drop
        self.in_proj = nn.Linear(2 * latent_dim, d_model)
        self.t_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.text_proj = nn.Linear(text_dim, d_model)
        self.null_text = nn.Parameter(torch.zeros(1, 1, d_model))
        self.blocks = nn.ModuleList(Block(d_model, heads, ff, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.out = nn.Linear(d_model, latent_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # data statistics (set once from training data, saved with the weights)
        self.register_buffer("z_scale", torch.ones(1))
        self.register_buffer("delta_scale", torch.ones(1))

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

    def loss(self, z_src, z_tgt, text_tok, text_mask, len_mask):
        """Rectified flow on delta = (z_tgt - z_src) / delta_scale; mean squared error over valid steps."""
        n = z_src.shape[0]
        x1 = (z_tgt - z_src) / self.delta_scale
        x0 = torch.randn_like(x1)
        t = torch.sigmoid(torch.randn(n, device=x1.device))  # logit-normal time steps
        x_t = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        drop = torch.rand(n, device=x1.device) < self.text_drop
        text, tmask = self.encode_text(text_tok, text_mask, drop)
        v = self.velocity(x_t, z_src, t, text, tmask, len_mask)
        err = ((v - (x1 - x0)) ** 2).mean(-1)
        return (err * len_mask).sum() / len_mask.sum().clamp(min=1)

    @torch.no_grad()
    def sample(self, z_src, text_tok, text_mask, len_mask, steps=10, cfg_scale=2.0, generator=None):
        """Euler steps from noise; returns z_src + delta_scale * delta (zeros past each length)."""
        n = z_src.shape[0]
        x = torch.randn(z_src.shape, device=z_src.device, generator=generator)
        text_c, mask_c = self.encode_text(text_tok, text_mask, torch.zeros(n, dtype=torch.bool, device=x.device))
        text_u, mask_u = self.encode_text(text_tok, text_mask, torch.ones(n, dtype=torch.bool, device=x.device))
        for i in range(steps):
            t = torch.full((n,), i / steps, device=x.device)
            v_c = self.velocity(x, z_src, t, text_c, mask_c, len_mask)
            if cfg_scale != 1.0:
                v_u = self.velocity(x, z_src, t, text_u, mask_u, len_mask)
                v_c = v_u + cfg_scale * (v_c - v_u)
            x = x + v_c / steps
        return (z_src + self.delta_scale * x) * len_mask[..., None]
