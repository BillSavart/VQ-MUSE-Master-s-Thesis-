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

Timing (optional, warp_layers > 0): two takes of one action are not in step, and "faster" or "pause first" is a change of
timing. A small head reads A (stretched uniformly) and the instruction and gives one speed per token; A is read along the
resulting monotone path before the change is added. It learns from the DTW match of A and B (warp_labels.py).
"""
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from cont_edit.ae30 import Auto30
from cont_edit.model import Block, WarpHead, timestep_embedding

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


def read_at(a, pos, frames):
    """a (N, Ta, 269) raw features, pos (N, T) fractional frames of A -> (N, T, 269); per-frame steps scale with the local
    speed of the path, frames past an item's own length repeat its last one. The uniform path gives pad_to(stretch())."""
    i = torch.minimum(pos.floor().long(), torch.full_like(pos, a.shape[1] - 1).long())
    f = (pos - i).unsqueeze(-1)
    j = (i + 1).clamp(max=a.shape[1] - 1)
    c = a.shape[-1]
    y = torch.gather(a, 1, i[..., None].expand(-1, -1, c)) * (1 - f) + torch.gather(a, 1, j[..., None].expand(-1, -1, c)) * f
    at = torch.arange(pos.shape[1], device=a.device)[None]
    ok = (at[:, :-1] < frames[:, None] - 1).float()  # the steps inside the item
    d = (pos[:, 1:] - pos[:, :-1]) * ok
    both = lambda v: nn.functional.pad(v, (1, 0)) + nn.functional.pad(v, (0, 1))  # noqa: E731
    speed = both(d) / both(ok).clamp(min=1)
    y = torch.where(torch.as_tensor(RATE, device=a.device), y * speed[..., None], y)
    last = torch.minimum(at, frames[:, None] - 1)
    return torch.gather(y, 1, last[..., None].expand(-1, -1, c))


def time_shift(pos, src_len, frames, patch):
    """what reading A along `pos` (N, T) did to its timing, one row per token (N, T / patch, 2): how far the frame read is from
    where a uniform stretch would read (tenths of A's length, positive = later in A), and the log of the local speed (frames of
    A per frame of the output, limited to 1/8 .. 8). Both 0 where A is read as it was recorded. As in EventRetime (arXiv
    2612.32385), which adds the displacement and "outside the source" to its tokens; our paths never leave A."""
    with torch.no_grad(), torch.autocast(pos.device.type, enabled=False):
        pos, end, last = pos.float(), (src_len[:, None] - 1).float().clamp(min=1), (frames[:, None] - 1).float().clamp(min=1)
        at = torch.arange(pos.shape[1], device=pos.device)[None].float()
        late = (pos - torch.minimum(at / last, torch.ones_like(at)) * end) / end * 10
        ok = (at[:, :-1] < last).float()
        both = lambda v: nn.functional.pad(v, (1, 0)) + nn.functional.pad(v, (0, 1))  # noqa: E731
        speed = (both((pos[:, 1:] - pos[:, :-1]) * ok) / both(ok).clamp(min=1)).clamp(1 / 8, 8).log()
        on = (at < frames[:, None]).float()
        mean = lambda v: (v * on).unflatten(1, (-1, patch)).sum(-1) / on.unflatten(1, (-1, patch)).sum(-1).clamp(min=1)  # noqa: E731
        return torch.stack([mean(late), mean(speed)], -1)


def route(x):
    """(..., T, 269) features -> place on the floor (..., T, 2) and heading (..., T), both from 0 at the first frame"""
    cum = lambda v: nn.functional.pad(torch.cumsum(v[..., :-1], -1), (1, 0))  # noqa: E731
    yaw = cum(x[..., 0])
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([cum(x[..., 1] * c + x[..., 2] * s), cum(x[..., 2] * c - x[..., 1] * s)], -1), yaw


def follow(out, a, d, sigma=6, trust=2.0):
    """numpy: the edit `out` (T, 269) on the route of A + d, d (T, 3) = place and heading relative to A. Only slow
    differences are corrected (Gaussian, sigma frames), so that the steps stay the edit's own. The farther d goes the less
    it is trusted against the route that the steps add up to (half at `trust` metres): its scale is compressed."""
    from scipy.ndimage import gaussian_filter1d
    with torch.no_grad():
        (p, yaw), (pa, ya) = (tuple(v.numpy() for v in route(torch.from_numpy(np.asarray(x, np.float64)))) for x in (out, a))
    w = 1 / (1 + (np.linalg.norm(d[:, :2], axis=1).max() / trust) ** 2)
    yaw = yaw + w * gaussian_filter1d(ya + d[:, 2] - yaw, sigma, mode="nearest")
    p = p + w * gaussian_filter1d(pa + d[:, :2] - p, sigma, axis=0, mode="nearest")
    p, yaw = p - p[:1], yaw - yaw[:1]
    if len(out) > 1:
        dp, c, s = np.diff(p, axis=0), np.cos(yaw[:-1]), np.sin(yaw[:-1])
        out[:-1, 0] = np.diff(yaw)
        out[:-1, 1], out[:-1, 2] = dp[:, 0] * c - dp[:, 1] * s, dp[:, 0] * s + dp[:, 1] * c
        out[-1, :3] = out[-2, :3]
    return out


def pad_to(x, n):
    return x if len(x) >= n else np.concatenate([x, np.repeat(x[-1:], n - len(x), 0)])


def captions_of(text_dir, i):
    """text_dir: a folder, or a list of folders of which the first that has the item is read"""
    dirs = text_dir if isinstance(text_dir, (list, tuple)) else [text_dir]
    path = next((p for p in (Path(d) / f"{i}.txt" for d in dirs[:-1]) if p.exists()), Path(dirs[-1]) / f"{i}.txt")
    with open(path, encoding="utf-8") as f:
        return [c for c in (line.split("#")[0].strip() for line in f) if c]


class EditPairs(Dataset):
    """(caption, A at B's length, B, frames), raw feature values, padded at the end to whole patches"""

    def __init__(self, store, ids, text_dir, patch=4, keep_prob=0.0, min_frames=12, timing=None, negatives=False, speed=0.0, first=False, seed=0):
        """seed: for the order in which an item takes its wordings in turn (wording)
        negatives: the caption becomes (caption, instruction of another real edit of the same A, or None)
        first: the caption becomes (caption, the first line of the item's file), for a teacher that reads that line
        timing: None, or a list of (folder of <id>.npy DTW paths in A's frames, 30 fps frames per label frame); then
        every item also has A on its own timeline and the path (uniform and flagged 0 where there is no label)
        speed: > 0: A and B together up to (1 + speed) times slower or faster, drawn anew each time; the edit stays the same"""
        self.timing, self.speed, self.first, self.seed = timing, speed, first, seed
        if first and negatives:
            raise ValueError("first and negatives use the same place")
        self.store, self.patch, self.keep_prob = store, patch, keep_prob
        self.ids = [i for i in ids if i in store.pairs and min(store.frames(i)) >= min_frames]
        self.text = {i: captions_of(text_dir, i) for i in self.ids}
        self.ids = [i for i in self.ids if self.text[i]]
        self.length = {}  # id -> frames of the output instead of B's (sampling only: B itself is then blank)
        self.same_a = None
        if negatives:
            self.same_a = {}
            for i in self.ids:
                self.same_a.setdefault(store.pairs[i][0], []).append(i)

    def negative(self, i):
        """a wording of another edit of i's source with another target and other words, or None"""
        (a, b), own = self.store.pairs[i], set(self.text[i])
        others = [j for j in self.same_a[a] if self.store.pairs[j][1] != b and own.isdisjoint(self.text[j])]
        return random.choice(self.text[random.choice(others)]) if others else None

    def frames(self, k):
        n = self.length.get(self.ids[k]) or self.store.frames(self.ids[k])[1]
        return int(math.ceil(n / self.patch) * self.patch)

    def captions(self):
        out = {c for v in self.text.values() for c in v}
        return sorted(out | set(KEEP_TEXTS) if self.keep_prob > 0 else out)

    def __len__(self):
        return len(self.ids)

    def wording(self, i, turn=None):
        """one of i's wordings: at random, or with turn (how often i was drawn before) each one once per round, in a new order every round"""
        t = self.text[i]
        if turn is None:
            return random.choice(t)
        done, at = divmod(turn, len(t))
        return t[random.Random(f"{self.seed}|{i}|{done}").sample(range(len(t)), len(t))[at]]

    def __getitem__(self, k):
        k, turn = k if isinstance(k, tuple) else (k, None)
        i = self.ids[k]
        a, b = self.store.pair(i)
        own = len(a)  # the timing labels count A's frames at its own speed
        if self.speed > 0:
            s = math.exp(random.uniform(-1, 1) * math.log(1 + self.speed))
            a, b = (stretch(x, max(2, round(len(x) * s))) for x in (a, b))
        if i in self.length:
            b = np.zeros((self.length[i], DIM), np.float32)
        caption, told = self.wording(i, turn), self.text[i][0]
        neg = self.negative(i) if self.same_a is not None else None
        if self.keep_prob > 0 and random.random() < self.keep_prob:
            caption, a, neg = random.choice(KEEP_TEXTS), stretch(a, len(b)), ""  # "": no negative, not even another item's
            b, told = a, caption
        n = len(b)
        m = int(math.ceil(n / self.patch) * self.patch)
        if self.same_a is not None:
            caption = caption, neg
        elif self.first:
            caption = caption, told
        item = caption, pad_to(stretch(a, n), m), pad_to(b, m), n
        if self.timing is None:
            return item
        pos, has = np.linspace(0, len(a) - 1, n), 1.0 if a is b or len(a) == n and np.array_equal(a, b) else 0.0
        for folder, scale in self.timing if not has else ():
            f = Path(folder) / f"{i}.npy"
            if f.exists():
                w = np.load(f) * scale * ((len(a) - 1) / max(own - 1, 1))
                pos = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(w)), w).clip(0, len(a) - 1)
                pos, has = np.maximum.accumulate(pos), 1.0
                break
        return (*item, a, np.concatenate([pos, np.full(m - n, pos[-1])]).astype(np.float32), has)


class Described(Dataset):
    """single clips with descriptions, as "edits" of no motion at all (A = one fixed frame, the mean) or, for a share
    other_a of the draws, of some other clip of about the same length: teaches the network what words look like as motion.
    Same items as EditPairs; with timing: A also on its own timeline, read uniformly, and no timing label."""

    def __init__(self, store, rows, patch=4, other_a=0.0, frames=(30, 600), captions=4, seed=0, rest=None, timing=False,
                 negatives=False):
        """rows: {clip, captions}; captions: at most this many per clip (their text features stay in memory)"""
        self.store, self.patch, self.other_a, self.timing, r = store, patch, other_a, timing, random.Random(seed)
        self.negatives = negatives  # the caption becomes (caption, None): no wrong instruction of its own
        rows = [x for x in rows if x["clip"] in store.at and frames[0] <= store.at[x["clip"]][2] <= frames[1]]
        rows.sort(key=lambda x: store.at[x["clip"]][2])
        self.ids = [x["clip"] for x in rows]
        self.text = {x["clip"]: r.sample(x["captions"], min(captions, len(x["captions"]))) for x in rows}
        if rest is None:
            rest = np.mean([store.get(c).mean(0) for c in r.sample(self.ids, min(2000, len(self.ids)))], 0)
            rest[RATE] = 0  # standing: no steps, no turning
        self.rest = rest.astype(np.float32)

    def frames(self, k):
        return int(math.ceil(self.store.at[self.ids[k]][2] / self.patch) * self.patch)

    def captions(self):
        return sorted({c for v in self.text.values() for c in v})

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        b = self.store.get(self.ids[k])
        n = len(b)
        m = int(math.ceil(n / self.patch) * self.patch)
        raw = np.repeat(self.rest[None], n, 0)
        if random.random() < self.other_a:
            j = min(max(k + random.randint(-500, 500), 0), len(self.ids) - 1)
            raw = self.store.get(self.ids[j])
        caption = random.choice(self.text[self.ids[k]])
        item = (caption, None) if self.negatives else caption, pad_to(stretch(raw, n), m), pad_to(b, m), n
        if not self.timing:
            return item
        pos = np.linspace(0, len(raw) - 1, n)
        return (*item, raw, np.concatenate([pos, np.full(m - n, pos[-1])]).astype(np.float32), 0.0)


class Both(Dataset):
    """several of the data sets above as one"""

    def __init__(self, parts):
        self.parts = parts
        self.at = [(p, k) for p in parts for k in range(len(p))]
        self.ids = [p.ids[k] for p, k in self.at]

    def frames(self, k):
        p, i = self.at[k]
        return p.frames(i)

    def captions(self):
        return sorted({c for p in self.parts for c in p.captions()})

    def __len__(self):
        return len(self.at)

    def __getitem__(self, k):
        p, i = self.at[k]
        return p[i]


def collate(items):
    T = max(len(x[1]) for x in items)
    a, b = (torch.zeros(len(items), T, DIM) for _ in range(2))
    for k, (_, x, y, *_) in enumerate(items):
        a[k, :len(x)] = torch.from_numpy(x)
        b[k, :len(y)] = torch.from_numpy(y)
    out = [x[0] for x in items], a, b, torch.tensor([len(x[1]) for x in items]), torch.tensor([x[3] for x in items])
    if len(items[0]) == 4:
        return out
    raw, pos = torch.zeros(len(items), max(len(x[4]) for x in items), DIM), torch.zeros(len(items), T)
    for k, x in enumerate(items):
        raw[k], pos[k] = torch.from_numpy(pad_to(x[4], raw.shape[1])), float(x[5][-1])
        pos[k, :len(x[5])] = torch.from_numpy(x[5])
    return *out, raw, torch.tensor([len(x[4]) for x in items]), pos, torch.tensor([x[6] for x in items])


class R30Editor(nn.Module):
    velocity_loss = False  # training only, set by r30_train.py on the trained copy: validation losses stay comparable
    word_drop = 0.0  # the same: share of an instruction's words that are hidden

    def __init__(self, patch=4, dims=256, d_model=512, layers=8, heads=8, ff=2048, text_dim=1024, dropout=0.1,
                 text_drop=0.1, dir_power=0.5, warp_layers=0, ae=None, ae_plain=False,
                 place=0.0, rhythm=0.0, local_layers=0, qk_norm=False, shift=False, whole=False):
        """ae: settings of an auto-encoder (ae30.py) -> the change is taken in its latent space.
        place > 0 (the weight of its loss): three more channels say where B is relative to A (place and heading). The other
        channels only say how far each step goes, so that small errors add up and "stay on A's route" is hard to say.
        rhythm > 0 (the weight of its loss): three more channels say how fast B moves relative to A (twice per token) and how
        much further through its motion it is. They are only generated along, the output does not use them.
        local_layers: self attention of the first layers reads only the nearest 3, 5, 7, ... tokens, as in "On Inductive
        Biases That Enable Generalization in Diffusion Transformers" (NeurIPS 2025): less learning by heart from ~10^4 items.
        qk_norm: bounded self-attention scores (model.py's Block), against trainings that break in the first block.
        shift: the network is also told how reading A along the timing head's path moved it in time (time_shift).
        whole (ablation, needs ae and ae_plain): the flow makes B's latent itself, not its difference from A's; A is only a condition."""
        super().__init__()
        self.patch, self.dims, self.text_drop, self.dir_power = patch, dims, text_drop, dir_power
        self.local_layers = local_layers
        token = patch * DIM
        self.place, self.rhythm, self.flow_dims = place, rhythm, dims + (3 if place else 0) + (3 if rhythm else 0)
        self.in_x, self.in_a = nn.Linear(self.flow_dims, d_model), nn.Linear(token, d_model)
        self.in_da = nn.Linear(dims, d_model)  # A in the change's own directions
        self.t_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.text_proj = nn.Linear(text_dim, d_model)
        self.null_text = nn.Parameter(torch.zeros(1, 1, d_model))
        self.blocks = nn.ModuleList(Block(d_model, heads, ff, dropout, qk_norm) for _ in range(layers))
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.out = nn.Linear(d_model, self.flow_dims)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # data statistics, fitted once and saved with the weights
        self.register_buffer("mean", torch.zeros(DIM))
        self.register_buffer("std", torch.ones(DIM))
        self.ae = Auto30(**ae).requires_grad_(False) if ae else None
        self.ae_plain, self.whole = ae_plain, whole
        if whole and not (ae and ae_plain):
            raise ValueError("whole needs an auto-encoder and ae_plain")
        if ae and self.ae.patch != patch:
            raise ValueError("patch must be the auto-encoder's")
        self.register_buffer("basis", torch.eye(ae["latent"] if ae else token)[:, :dims].clone())
        self.register_buffer("dir_std", torch.ones(dims))
        if place:
            self.register_buffer("place_std", torch.ones(3))
        if rhythm:
            if patch % 2:
                raise ValueError("rhythm needs an even patch")
            self.register_buffer("rhythm_std", torch.ones(3))
        self.warp = WarpHead(token, d_model, warp_layers, heads, ff, dropout) if warp_layers > 0 else None
        self.in_shift = None
        if shift:
            if self.warp is None:
                raise ValueError("shift needs the timing head")
            self.in_shift = nn.Parameter(torch.zeros(2, d_model))  # from zero and without random numbers: starts as the same network

    # ---------------------------------------------------------------- features <-> tokens
    def tokens(self, x):
        return x.reshape(x.shape[0], x.shape[1] // self.patch, -1)

    def fit(self, batches):
        """batches: list of (A, B, frames); one std per feature group, then the change's principal directions"""
        dev = self.mean.device
        if self.place:
            v = torch.cat([self.place_of(a, b)[torch.arange(a.shape[1] // self.patch)[None] < torch.ceil(ns[:, None] / self.patch)]
                           for a, b, ns in ((x.to(dev), y.to(dev), n.to(dev).cpu()) for x, y, n in batches)])
            self.place_std.copy_(self.place_std * (v ** 2).mean(0).sqrt().clamp(min=1e-3))
        if self.rhythm:
            v = []
            for a, b, ns in batches:
                m = torch.arange(a.shape[1] // self.patch)[None] < torch.ceil(ns[:, None] / self.patch)
                v.append(self.rhythm_of(a.to(dev), b.to(dev), m.float().to(dev))[m.to(dev)])
            self.rhythm_std.copy_(self.rhythm_std * (torch.cat(v) ** 2).mean(0).sqrt().clamp(min=1e-3))
        if self.ae is not None:
            self.mean.copy_(self.ae.mean)
            self.std.copy_(self.ae.std)
            c, m, e = 0, 0, 0.0
            for a, b, ns in batches:
                n = (torch.ceil(ns / self.patch) * self.patch).to(dev)
                d = self.ae.encode(b.to(dev), n)
                d = (d if self.whole else d - self.ae.encode(a.to(dev), n)).cpu()
                d = d[torch.arange(d.shape[1])[None] < torch.ceil(ns[:, None] / self.patch)].double()
                c, m, e = c + d.T @ d, m + len(d), e + float((d ** 2).sum())
            return self._directions(c / m)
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
        return self._directions(c / m)

    def _directions(self, cov):
        dev = self.mean.device
        lam, w = torch.linalg.eigh(cov)
        lam, w = lam.flip(0).clamp(min=0), w.flip(1)
        self.basis.copy_(w[:, :self.dims].float().to(dev))
        self.dir_std.copy_(lam[:self.dims].sqrt().clamp(min=1e-4).float().to(dev))
        return float(lam[:self.dims].sum() / lam.sum())

    def to_x(self, change):
        """(N, T, 269) change in feature units -> (N, T / patch, dims), unit variance"""
        with torch.autocast(change.device.type, enabled=False):
            return self.tokens(change.float() / self.std) @ self.basis / self.dir_std

    FINE = 0.1  # metres and radians: differences below this are kept on a linear scale, larger ones are compressed

    def place_of(self, a, b):
        """where B is relative to A, one value per token: (N, T / patch, 3)"""
        with torch.no_grad(), torch.autocast(a.device.type, enabled=False):
            (pa, ya), (pb, yb) = route(a.float()), route(b.float())
            d = torch.cat([pb - pa, (yb - ya)[..., None]], -1)
            d = d.reshape(d.shape[0], -1, self.patch, 3).mean(2)
            return torch.asinh(d / self.FINE) / self.place_std

    SLOW = 0.003  # metres per frame (9 cm/s): mean joint speeds below this count as standing still

    def rhythm_of(self, a, b, mask):
        """how fast B moves relative to A: the log ratio of the mean joint speeds in each half of a token, and how much
        further through its whole motion B is than A (0 .. 1): (N, T / patch, 3)"""
        with torch.no_grad(), torch.autocast(a.device.type, enabled=False):
            half, on = self.patch // 2, mask.float().repeat_interleave(self.patch, 1)
            sa, sb = (x[..., GROUPS["vel"]].float().unflatten(-1, (-1, 3)).norm(dim=-1).mean(-1) for x in (a, b))
            ratio = ((sb.unflatten(1, (-1, half)).mean(-1) + self.SLOW) / (sa.unflatten(1, (-1, half)).mean(-1) + self.SLOW)).log()
            ca, cb = ((s + 1e-4) * on for s in (sa, sb))
            ca, cb = (c.cumsum(1) / c.sum(1, keepdim=True) for c in (ca, cb))
            ahead = (cb - ca).unflatten(1, (-1, self.patch)).mean(-1)
            return torch.cat([ratio.unflatten(1, (-1, 2)), ahead[..., None]], -1) / self.rhythm_std

    def place_frames(self, v, mask):
        """the three channels -> metres and radians at every frame (N, T, 3)"""
        with torch.autocast(v.device.type, enabled=False):
            d = torch.sinh((v.float() * self.place_std).clamp(-6, 6)) * self.FINE
            last = mask.sum(1).long().clamp(min=1) - 1
            d = torch.where(mask[..., None].bool(), d, d.gather(1, last[:, None, None].expand(-1, 1, 3)))
            return nn.functional.interpolate(d.transpose(1, 2), scale_factor=self.patch, mode="linear", align_corners=False).transpose(1, 2)

    def code(self, a, mask):
        """the auto-encoder's latent of A (None without one); the loss needs it twice, so it is computed once"""
        if self.ae is None:
            return None
        with torch.no_grad(), torch.autocast(a.device.type, enabled=False):
            return self.ae.encode(a, mask.sum(1) * self.patch)

    def target(self, a, b, mask, za=None):
        """B - A as the flow's clean variable; za: code(a, mask) if known"""
        x = self._target(a, b, mask, za)
        more = ([self.place_of(a, b)] if self.place else []) + ([self.rhythm_of(a, b, mask)] if self.rhythm else [])
        return torch.cat([x, *more], -1) if more else x

    def _target(self, a, b, mask, za=None):
        if self.ae is None:
            return self.to_x(b - a)
        za = self.code(a, mask) if za is None else za
        with torch.no_grad(), torch.autocast(a.device.type, enabled=False):
            return (self.code(b, mask) - (0 if self.whole else za)) @ self.basis / self.dir_std

    def change_of(self, a, x, mask):
        """the flow's variable -> the change of A in feature units. Whatever the auto-encoder loses of A stays A's, or with
        ae_plain the output is the decoded motion itself"""
        if self.ae is None:
            return self.to_change(x)
        with torch.no_grad(), torch.autocast(a.device.type, enabled=False):
            n, T = mask.sum(1), a.shape[1]
            # the decoder looks past the end: always show it the last token 12 times more, whatever the batch's length
            more = lambda v: self.ae.hold(nn.functional.pad(v, (0, 0, 0, 12)), n)  # noqa: E731
            z = more(self.ae.encode(a, n * self.patch))
            new = more((x.float() * self.dir_std) @ self.basis.T)
            y = self.ae.decode(new if self.whole else z + new)[:, :T]
            return y - (a if self.ae_plain else self.ae.decode(z)[:, :T])

    def to_change(self, x):
        with torch.autocast(x.device.type, enabled=False):
            d = (x.float() * self.dir_std) @ self.basis.T
            return d.reshape(d.shape[0], -1, DIM) * self.std

    # ---------------------------------------------------------------- timing
    def path(self, a_lin, src_len, frames, tok, tmask, mask):
        """where to read A for every output frame: (N, T) positions from 0 to src_len - 1 at each item's last frame"""
        text, tm = self.encode_text(tok, tmask)
        u = self.warp(self.frames_of(a_lin), text, tm, mask).float()
        T = a_lin.shape[1]
        # one log speed per token, linear in between, so that the speed has no jumps
        last = mask.sum(1).long().clamp(min=1) - 1
        u = torch.where(mask.bool(), u, u.gather(1, last[:, None]))
        u = nn.functional.interpolate(u[:, None], size=T, mode="linear", align_corners=False)[:, 0]
        step = torch.arange(T - 1, device=u.device)[None] < (frames[:, None] - 1)
        v = torch.softmax(u[:, :-1].masked_fill(~step, float("-inf")), -1).nan_to_num(0.0)
        return torch.cat([torch.zeros_like(v[:, :1]), v.cumsum(1)], 1).clamp(max=1) * (src_len[:, None] - 1)

    @staticmethod
    def path_loss(pos, true, has, src_len, frames):
        """mean distance to the DTW path as a share of A's length"""
        w = (torch.arange(pos.shape[1], device=pos.device)[None] < frames[:, None]).float() * has[:, None]
        return ((pos - true).abs() / (src_len[:, None] - 1).clamp(min=1) * w).sum() / w.sum().clamp(min=1)

    # ---------------------------------------------------------------- flow
    def encode_text(self, tok, mask, drop=None):
        t, m = self.text_proj(tok), mask.bool()
        if drop is not None and bool(drop.any()):
            t = torch.cat([t, self.null_text.expand(t.shape[0], 1, -1)], 1)
            m = torch.cat([m & ~drop[:, None], drop[:, None]], 1)
        return t, m

    def frames_of(self, a):
        """A's normalized frames, one row per token"""
        with torch.autocast(a.device.type, enabled=False):
            return self.tokens((a.float() - self.mean) / self.std)

    def prepare(self, a, mask, za=None, shift=None):
        """A's part of the input: normalized frames, and the same in the change's directions; za: code(a, mask) if known;
        shift: time_shift() of the path that A was read along, for a network that is told"""
        if (shift is None) != (self.in_shift is None):
            raise ValueError("this network needs the time shift of A" if shift is None else "this network does not read a time shift")
        return self._prepare(a, mask, za) + (() if shift is None else (shift,))

    def _prepare(self, a, mask, za):
        z = self.frames_of(a)
        with torch.autocast(a.device.type, enabled=False):
            if self.ae is None:
                return z, z @ self.basis
            return z, (self.code(a, mask) if za is None else za) @ self.basis

    def net(self, x_t, cond, t, text, text_mask, mask):
        s = (t ** 2 + (1 - t) ** 2).sqrt()[:, None, None]
        h = self.in_x(x_t / s) + self.in_a(cond[0]) + self.in_da(cond[1])
        if self.in_shift is not None:
            h = h + cond[2].to(h.dtype) @ self.in_shift.to(h.dtype)
        temb = self.t_mlp(timestep_embedding(t, h.shape[-1]))
        pos = torch.arange(h.shape[1], device=h.device)
        far = (pos[:, None] - pos[None]).abs() if self.local_layers else None
        for i, blk in enumerate(self.blocks):
            see = mask
            if i < self.local_layers:  # padded steps read themselves: a row without any step would give NaN
                see = (mask.bool()[:, None] & (far <= i + 1)) | (far == 0)
            h = blk(h, temb, pos, see, text, text_mask)
        return self.out(self.norm(h))

    def velocity(self, x_t, cond, t, text, text_mask, mask):
        """v = x1 - x0 at x_t = t x1 + (1 - t) x0: the best linear guess from x_t plus the network's part"""
        s2 = (t ** 2 + (1 - t) ** 2)[:, None, None]
        return (2 * t[:, None, None] - 1) / s2 * x_t + self.net(x_t, cond, t, text, text_mask, mask).float() / s2.sqrt()

    def loss(self, a, b, tok, tmask, mask, per_item=False, neg=None, tau=0.1, shift=None, teach=None):
        """teach: (another trained network with the same data statistics, tok, tmask) -> also how far this network's answer is from that one's,
        which reads its own words for the same noisy change (SATO, arXiv 2405.01461, keeps its accuracy this way); without the items whose text is dropped
        neg: (rows, tok, tmask) of instructions that do not describe the edit -> also the pair loss (MinPair, arXiv
        2611.32549): the same noisy change must be explained better by its own instruction than by the other one,
        softplus((e+ - e-) / (tau e+)), so that the network has to read which edit is asked for"""
        za = self.code(a, mask)
        x1 = self.target(a, b, mask, za)
        x0 = torch.randn_like(x1)
        t = torch.rand(len(a), device=a.device)
        tt = t[:, None, None]
        s2 = tt ** 2 + (1 - tt) ** 2
        x_t = tt * x1 + (1 - tt) * x0
        goal = (x1 - x0 - (2 * tt - 1) / s2 * x_t) * s2.sqrt()  # unit variance at every t
        drop = torch.rand(len(a), device=a.device) < self.text_drop
        if self.word_drop > 0:  # training: hide some of the words; an instruction always keeps at least one
            left = tmask.bool() & (torch.rand(tmask.shape, device=tmask.device) >= self.word_drop)
            tmask = torch.where(left.any(1, keepdim=True), left, tmask.bool())
        text, tm = self.encode_text(tok, tmask, drop)
        cond, n, rows = self.prepare(a, mask, za, shift), len(a), None
        if teach is not None:
            if neg is not None:
                raise ValueError("a teacher and wrong instructions together are not supported")
            with torch.no_grad():
                known = teach[0].net(x_t, teach[0].prepare(a, mask, za, shift), t, *teach[0].encode_text(*teach[1:]), mask).float()
        w = self.dir_std ** (2 * self.dir_power)
        if neg is not None:
            use = ~drop[neg[0]]
            if bool(use.any()):
                rows = neg[0][use]
                nt, nm = self.encode_text(neg[1][use], neg[2][use])
                L = max(text.shape[1], nt.shape[1])
                fill = lambda x: nn.functional.pad(x, (0, 0, 0, L - x.shape[1]) if x.dim() == 3 else (0, L - x.shape[1]))  # noqa: E731
                text, tm = torch.cat([fill(text), fill(nt)]), torch.cat([fill(tm), fill(nm)])
                x_t, t, mask, goal = (torch.cat([x, x[rows]]) for x in (x_t, t, mask, goal))
                cond = tuple(torch.cat([x, x[rows]]) for x in cond)
        f = self.net(x_t, cond, t, text, tm, mask).float()
        err = (f - goal) ** 2
        if self.velocity_loss:  # the plain velocity error, as cont_edit/model.py: twice the weight at t = 0.5 (mean weight 1)
            err = err / (t ** 2 + (1 - t) ** 2)[:, None, None] * (2 / math.pi)
        p = self.dims + (3 if self.place else 0)
        err = ((err[..., :self.dims] * (w / w.mean())).mean(-1)
               + (self.place * err[..., self.dims:p].mean(-1) if self.place else 0)
               + (self.rhythm * err[..., p:].mean(-1) if self.rhythm else 0)) * mask
        if neg is not None:
            each = err.sum(1) / mask.sum(1).clamp(min=1)
            pair = err.sum() * 0
            if rows is not None:
                pos = each[rows]
                pair = nn.functional.softplus((pos - each[n:]) / (tau * pos.detach().clamp(min=1e-8))).mean()
            return err[:n].sum() / mask[:n].sum().clamp(min=1), pair
        if teach is not None:
            read = mask * ~drop[:, None]
            far = (((f - known)[..., :self.dims] ** 2 * (w / w.mean())).mean(-1) * read).sum() / read.sum().clamp(min=1)
            return err.sum() / mask.sum().clamp(min=1), far
        if per_item:
            return err.sum(1) / mask.sum(1).clamp(min=1)
        return err.sum() / mask.sum().clamp(min=1)

    @torch.no_grad()
    def sample(self, a, tok, tmask, mask, steps=10, cfg=2.0, generator=None, scales=None, shift=None):
        """-> the change (N, T, 269) in feature units; scales: a list of them instead, the flow's variable multiplied by each
        of these before it is decoded (with an auto-encoder not the same as scaling the decoded change: that averages the
        output with A frame by frame, two rhythms at once)"""
        n, cond = len(a), self.prepare(a, mask, shift=shift)
        x = torch.randn(n, a.shape[1] // self.patch, self.flow_dims, device=a.device, generator=generator)
        yes = torch.ones(n, dtype=torch.bool, device=a.device)
        tc, mc = self.encode_text(tok, tmask)
        tu, mu = self.encode_text(tok, tmask, yes)
        for k in range(steps):
            t = torch.full((n,), k / steps, device=a.device)
            v = self.velocity(x, cond, t, tc, mc, mask)
            if cfg != 1.0:
                u = self.velocity(x, cond, t, tu, mu, mask)
                w = torch.full((self.flow_dims,), float(cfg), device=a.device)
                w[self.dims:] = 1.0  # no guidance on the place: it would push the route too far (checked on validation)
                v = u + w * (v - u)
            x = x + v / steps
        full = mask.repeat_interleave(self.patch, 1)[..., None]
        outs = []
        for s in (1.0,) if scales is None else scales:
            out = self.change_of(a, s * x[..., :self.dims], mask)
            if self.place:  # three more columns: the place relative to A, for finish()
                out = torch.cat([out, s * self.place_frames(x[..., self.dims:self.dims + 3], mask)], -1)
            outs.append(out * full)
        return outs[0] if scales is None else outs


def finish(a, change, strength=1.0, smooth=7):
    """numpy (T, 269): A + the smoothed change (Savitzky-Golay over the patches' edges); change with three more columns:
    on the route they give"""
    d, change = change[:, DIM:], change[:, :DIM]
    if smooth and len(a) >= smooth:
        from scipy.signal import savgol_filter
        change = savgol_filter(change, smooth, 2, axis=0)
    out = a + strength * change
    if d.shape[1]:
        out = follow(out, a, strength * d)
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
