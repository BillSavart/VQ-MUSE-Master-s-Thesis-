"""12-16: residual editor on a 30 fps format with real joint rotations ("rot30", 269 numbers per frame), no auto-encoder.

    output = A (read at the output's length, exactly as it is) + change,   change ~ rectified flow given A and the text

Differences to cont_edit/model.py, each from a measured problem of that editor:
- Format: HumanML3D features lose the bones' twist and mix 20 and 30 fps sources; rot30 keeps both sources' rotations.
- No auto-encoder: a token is `patch` frames of normalized features. The change B - A is kept in its leading principal
  directions (fitted on the training edits): 256 of 1076 numbers per 4 frames give B back to 0.5-0.7 cm, better than the
  trained auto-encoder, and whatever is not edited stays A's own frames. Block edges are smoothed in the change only.
- The flow variable has unit variance per direction, and the part of the velocity that a linear guess already gives is
  added by formula (precondition), so the network's capacity is not spent on passing the noise through.
- Uniform noise levels: the instruction matters most near pure noise, where the logit-normal hardly draws.
"""
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from cont_edit.model import Block, timestep_embedding

DIM = 269
GROUPS = {"yaw": slice(0, 1), "root_xz": slice(1, 3), "root_y": slice(3, 4), "tilt": slice(4, 10),
          "rot": slice(10, 136), "pos": slice(136, 199), "vel": slice(199, 265), "contact": slice(265, 269)}
RATE = np.zeros(DIM, bool)  # per-frame steps: they scale when a clip is stretched
for _g in ("yaw", "root_xz", "vel"):
    RATE[GROUPS[_g]] = True
KEEP_TEXTS = ("Keep the motion unchanged.", "Leave the motion as it is.", "Do the same motion again without any change.",
              "Repeat the motion exactly.", "Make no changes to the motion.")


class Store:
    """clips of the rot30 format, 16 bit, one file per part (written by r30_store.py)"""

    def __init__(self, path, parts=("bones", "motionfix")):
        unit = np.ones(DIM)
        for g, r in (("root_xz", 0.5), ("root_y", 4.0), ("pos", 4.0), ("vel", 0.5)):
            unit[GROUPS[g]] = r
        self.unit = (unit / 32767).astype(np.float32)
        self.at, self.pairs, self.x = {}, {}, {}
        for part in parts:
            d = Path(path) / part
            if not (d / "done").exists():
                raise FileNotFoundError(f"clip store part {part} is missing")
            with open(d / "index.jsonl") as f:
                self.at.update({r["clip"]: (part, r["start"], r["frames"]) for r in map(json.loads, f)})
            with open(d / "pairs.jsonl") as f:
                self.pairs.update({r["id"]: (r["a"], r["b"]) for r in map(json.loads, f)})
            self.x[part] = np.memmap(d / "frames.i16", np.int16, "r").reshape(-1, DIM)

    def get(self, clip):
        part, s, n = self.at[clip]
        return self.x[part][s:s + n].astype(np.float32) * self.unit

    def pair(self, i):
        a, b = self.pairs[i]
        return self.get(a), self.get(b)

    def frames(self, i):
        a, b = self.pairs[i]
        return self.at[a][2], self.at[b][2]


def stretch(a, n):
    """(T, 269) read uniformly at n frames, both ends fixed; steps per frame scale with the speed"""
    if len(a) == n:
        return a
    t = np.linspace(0, len(a) - 1, n)
    i = np.minimum(t.astype(int), max(len(a) - 2, 0))
    w = (t - i)[:, None].astype(np.float32)
    y = a[i] * (1 - w) + a[np.minimum(i + 1, len(a) - 1)] * w
    y[:, RATE] *= (len(a) - 1) / max(n - 1, 1)
    return y


def pad_to(x, n):
    return x if len(x) >= n else np.concatenate([x, np.repeat(x[-1:], n - len(x), 0)])


def captions_of(text_dir, i):
    with open(Path(text_dir) / f"{i}.txt", encoding="utf-8") as f:
        return [c for c in (line.split("#")[0].strip() for line in f) if c]


class EditPairs(Dataset):
    """(caption, A at B's length, B, frames), raw feature values, padded at the end to whole patches"""

    def __init__(self, store, ids, text_dir, patch=4, keep_prob=0.0, min_frames=12):
        self.store, self.patch, self.keep_prob = store, patch, keep_prob
        self.ids = [i for i in ids if i in store.pairs and min(store.frames(i)) >= min_frames]
        self.text = {i: captions_of(text_dir, i) for i in self.ids}
        self.ids = [i for i in self.ids if self.text[i]]

    def frames(self, k):
        return int(math.ceil(self.store.frames(self.ids[k])[1] / self.patch) * self.patch)

    def captions(self):
        out = {c for v in self.text.values() for c in v}
        return sorted(out | set(KEEP_TEXTS) if self.keep_prob > 0 else out)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        i = self.ids[k]
        a, b = self.store.pair(i)
        caption = random.choice(self.text[i])
        if self.keep_prob > 0 and random.random() < self.keep_prob:
            caption, a = random.choice(KEEP_TEXTS), stretch(a, len(b))
            b = a
        n = len(b)
        m = int(math.ceil(n / self.patch) * self.patch)
        return caption, pad_to(stretch(a, n), m), pad_to(b, m), n


def collate(items):
    T = max(len(x[1]) for x in items)
    a, b = (torch.zeros(len(items), T, DIM) for _ in range(2))
    for k, (_, x, y, _) in enumerate(items):
        a[k, :len(x)] = torch.from_numpy(x)
        b[k, :len(y)] = torch.from_numpy(y)
    return [x[0] for x in items], a, b, torch.tensor([len(x[1]) for x in items]), torch.tensor([x[3] for x in items])


class R30Editor(nn.Module):
    def __init__(self, patch=4, dims=256, d_model=512, layers=8, heads=8, ff=2048, text_dim=1024, dropout=0.1,
                 text_drop=0.1, dir_power=0.5):
        super().__init__()
        self.patch, self.dims, self.text_drop, self.dir_power = patch, dims, text_drop, dir_power
        token = patch * DIM
        self.in_x, self.in_a = nn.Linear(dims, d_model), nn.Linear(token, d_model)
        self.in_da = nn.Linear(dims, d_model)  # A in the change's own directions
        self.t_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.text_proj = nn.Linear(text_dim, d_model)
        self.null_text = nn.Parameter(torch.zeros(1, 1, d_model))
        self.blocks = nn.ModuleList(Block(d_model, heads, ff, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.out = nn.Linear(d_model, dims)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # data statistics, fitted once and saved with the weights
        self.register_buffer("mean", torch.zeros(DIM))
        self.register_buffer("std", torch.ones(DIM))
        self.register_buffer("basis", torch.eye(token)[:, :dims].clone())
        self.register_buffer("dir_std", torch.ones(dims))

    # ---------------------------------------------------------------- features <-> tokens
    def tokens(self, x):
        return x.reshape(x.shape[0], x.shape[1] // self.patch, -1)

    def fit(self, batches):
        """batches: list of (A, B, frames); one std per feature group, then the change's principal directions"""
        dev = self.mean.device
        fr = torch.cat([b[k, :n] for _, b, ns in batches for k, n in enumerate(ns.tolist())]).double()
        self.mean.copy_(fr.mean(0).float())
        sd = fr.std(0)
        for g in GROUPS.values():
            self.std[g] = sd[g].mean().float()
        c, m, e = 0, 0, 0.0
        for a, b, ns in batches:
            d = self.tokens((b - a) / self.std.to(b.device))
            keep = torch.arange(d.shape[1])[None] < torch.ceil(ns[:, None] / self.patch)
            d = d[keep.to(d.device)].double()
            c, m, e = c + d.T @ d, m + len(d), e + float((d ** 2).sum())
        lam, w = torch.linalg.eigh(c / m)
        lam, w = lam.flip(0).clamp(min=0), w.flip(1)
        self.basis.copy_(w[:, :self.dims].float().to(dev))
        self.dir_std.copy_(lam[:self.dims].sqrt().clamp(min=1e-4).float().to(dev))
        return float(lam[:self.dims].sum() / lam.sum())

    def to_x(self, change):
        """(N, T, 269) change in feature units -> (N, T / patch, dims), unit variance"""
        with torch.autocast(change.device.type, enabled=False):
            return self.tokens(change.float() / self.std) @ self.basis / self.dir_std

    def to_change(self, x):
        with torch.autocast(x.device.type, enabled=False):
            d = (x.float() * self.dir_std) @ self.basis.T
            return d.reshape(d.shape[0], -1, DIM) * self.std

    # ---------------------------------------------------------------- flow
    def encode_text(self, tok, mask, drop=None):
        t, m = self.text_proj(tok), mask.bool()
        if drop is not None and bool(drop.any()):
            t = torch.cat([t, self.null_text.expand(t.shape[0], 1, -1)], 1)
            m = torch.cat([m & ~drop[:, None], drop[:, None]], 1)
        return t, m

    def prepare(self, a):
        """A's part of the input: normalized frames, and the same in the change's directions"""
        with torch.autocast(a.device.type, enabled=False):
            z = self.tokens((a.float() - self.mean) / self.std)
            return z, z @ self.basis

    def net(self, x_t, cond, t, text, text_mask, mask):
        s = (t ** 2 + (1 - t) ** 2).sqrt()[:, None, None]
        h = self.in_x(x_t / s) + self.in_a(cond[0]) + self.in_da(cond[1])
        temb = self.t_mlp(timestep_embedding(t, h.shape[-1]))
        pos = torch.arange(h.shape[1], device=h.device)
        for blk in self.blocks:
            h = blk(h, temb, pos, mask, text, text_mask)
        return self.out(self.norm(h))

    def velocity(self, x_t, cond, t, text, text_mask, mask):
        """v = x1 - x0 at x_t = t x1 + (1 - t) x0: the best linear guess from x_t plus the network's part"""
        s2 = (t ** 2 + (1 - t) ** 2)[:, None, None]
        return (2 * t[:, None, None] - 1) / s2 * x_t + self.net(x_t, cond, t, text, text_mask, mask).float() / s2.sqrt()

    def loss(self, a, b, tok, tmask, mask, per_item=False):
        x1 = self.to_x(b - a)
        x0 = torch.randn_like(x1)
        t = torch.rand(len(a), device=a.device)
        tt = t[:, None, None]
        s2 = tt ** 2 + (1 - tt) ** 2
        x_t = tt * x1 + (1 - tt) * x0
        goal = (x1 - x0 - (2 * tt - 1) / s2 * x_t) * s2.sqrt()  # unit variance at every t
        text, tm = self.encode_text(tok, tmask, torch.rand(len(a), device=a.device) < self.text_drop)
        f = self.net(x_t, self.prepare(a), t, text, tm, mask).float()
        w = self.dir_std ** (2 * self.dir_power)
        err = ((f - goal) ** 2 * (w / w.mean())).mean(-1) * mask
        if per_item:
            return err.sum(1) / mask.sum(1).clamp(min=1)
        return err.sum() / mask.sum().clamp(min=1)

    @torch.no_grad()
    def sample(self, a, tok, tmask, mask, steps=10, cfg=2.0, generator=None):
        """-> the change (N, T, 269) in feature units"""
        n, cond = len(a), self.prepare(a)
        x = torch.randn(n, a.shape[1] // self.patch, self.dims, device=a.device, generator=generator)
        yes = torch.ones(n, dtype=torch.bool, device=a.device)
        tc, mc = self.encode_text(tok, tmask)
        tu, mu = self.encode_text(tok, tmask, yes)
        for k in range(steps):
            t = torch.full((n,), k / steps, device=a.device)
            v = self.velocity(x, cond, t, tc, mc, mask)
            if cfg != 1.0:
                u = self.velocity(x, cond, t, tu, mu, mask)
                v = u + cfg * (v - u)
            x = x + v / steps
        return self.to_change(x) * mask.repeat_interleave(self.patch, 1)[..., None]


def finish(a, change, strength=1.0, smooth=7):
    """numpy (T, 269): A + the smoothed change (Savitzky-Golay over the patches' edges)"""
    if smooth and len(a) >= smooth:
        from scipy.signal import savgol_filter
        change = savgol_filter(change, smooth, 2, axis=0)
    out = a + strength * change
    out[:, GROUPS["contact"]] = out[:, GROUPS["contact"]].clip(0, 1)
    return out.astype(np.float32)


class TextBank:
    """T5 features of every caption, computed once and kept in half precision"""

    def __init__(self, encoder, captions, device, batch=128):
        self.at, self.device = {}, device
        self.add(encoder, captions, batch)

    @torch.no_grad()
    def add(self, encoder, captions, batch=128):
        todo = sorted({c for c in captions if c not in self.at}, key=len)
        for s in range(0, len(todo), batch):
            tok, mask = encoder.get_text_embeddings(todo[s:s + batch])
            for c, x, m in zip(todo[s:s + batch], tok, mask):
                self.at[c] = x[:max(1, int(m.sum()))].half().cpu()

    def __call__(self, captions):
        xs = [self.at[c] for c in captions]
        L = max(len(x) for x in xs)
        tok, mask = torch.zeros(len(xs), L, xs[0].shape[1]), torch.zeros(len(xs), L)
        for k, x in enumerate(xs):
            tok[k, :len(x)], mask[k, :len(x)] = x.float(), 1
        return tok.to(self.device, non_blocking=True), mask.to(self.device, non_blocking=True)
