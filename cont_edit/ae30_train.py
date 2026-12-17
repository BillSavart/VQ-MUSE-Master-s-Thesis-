"""Train the rot30 auto-encoder (ae30.py) on windows of single clips.

    python cont_edit/ae30_train.py --store <dir> --parts bones,rest,motionfix --clips <file> --val-ids <file> --out <dir>
--clips: one clip name per line (training clips only); --val-ids: pairs, scored as the editor uses it:
B = A + decode(encode(B)) - decode(encode(A)).
"""
import argparse
import copy
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cont_edit.ae30 import DIM, Auto30  # noqa: E402
from cont_edit.r30 import GROUPS, RATE, Store, pad_to, stretch  # noqa: E402

WEIGHT = {"yaw": 10.0, "root_xz": 10.0, "root_y": 5.0, "tilt": 2.0, "rot": 2.0, "pos": 1.0, "vel": 0.5, "contact": 0.3}


class Windows(Dataset):
    """a random window of a random clip; long clips are drawn more often. Short clips repeat their last frame."""

    def __init__(self, store, clips, frames, size):
        self.store, self.clips, self.frames, self.size = store, clips, frames, size
        n = np.array([store.at[c][2] for c in clips], float)
        self.p = np.cumsum(np.maximum(n, frames)) / np.maximum(n, frames).sum()

    def __len__(self):
        return self.size

    def __getitem__(self, k):
        x = self.store.get(self.clips[min(int(np.searchsorted(self.p, random.random())), len(self.clips) - 1)])
        s = random.randint(0, max(0, len(x) - self.frames))
        return torch.from_numpy(pad_to(x[s:s + self.frames], self.frames))


def seed_worker(k):
    random.seed(torch.initial_seed() % 2 ** 32)


def route(x):
    """place on the floor (N, T, 2) from the turning and the steps (feature units)"""
    yaw = F.pad(torch.cumsum(x[:, :-1, 0], 1), (1, 0))
    c, s = torch.cos(yaw), torch.sin(yaw)
    step = torch.stack([x[..., 1] * c + x[..., 2] * s, x[..., 2] * c - x[..., 1] * s], -1)
    return F.pad(torch.cumsum(step[:, :-1], 1), (0, 0, 1, 0))


def accel(y, x, w):
    """mean error of the accelerations, normalized frames: second differences, first ones where a channel is already a step
    per frame; contacts are left out. The frame error alone leaves small errors that change sign from frame to frame."""
    rate = torch.as_tensor(RATE, device=y.device)
    keep = w * (torch.arange(DIM, device=y.device) < GROUPS["contact"].start)
    d = torch.diff(y - x, dim=1)
    return (d[:, 1:].abs() * (keep * rate)).mean() + (torch.diff(d, dim=1).abs() * (keep * ~rate)).mean()


@torch.no_grad()
def score(ae, store, ids, dev):
    e = []
    for i in ids:
        a, b = store.pair(i)
        n, p = len(b), ae.patch
        m = math.ceil(n / p) * p
        a, b = (torch.from_numpy(pad_to(x, m))[None].to(dev) for x in (stretch(a, n), b))
        db = ae.decode(ae.encode(b))
        r = a + db - ae.decode(ae.encode(a))
        pos = lambda x: 100 * float((x - b)[0, :n, GROUPS["pos"]].reshape(n, 21, 3).norm(dim=-1).mean())  # noqa: E731
        way = lambda x: 100 * float((route(x) - route(b))[0, :n].norm(dim=-1).mean())  # noqa: E731
        rot = lambda x: float((x - b)[0, :n, GROUPS["rot"]].abs().mean())  # noqa: E731
        e.append((pos(db), way(db), rot(db), pos(r), way(r), rot(r)))
    return np.mean(e, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--parts", default="bones,rest,motionfix")
    ap.add_argument("--clips", required=True)
    ap.add_argument("--val-ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--strides", default="2,3")
    ap.add_argument("--latent", type=int, default=128)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--every", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--kl", type=float, default=1e-4)
    ap.add_argument("--path-weight", type=float, default=0.5, help="weight of the place error, metres")
    ap.add_argument("--accel", type=float, default=0.0, help="weight of the acceleration error (see accel)")
    ap.add_argument("--decoder-of", help="train only the decoder of this auto-encoder again: its latent space stays, so that "
                    "editors trained in it can use the result (r30_swap_ae.py)")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    store = Store(a.store, a.parts.split(","))
    with open(a.clips) as f:
        clips = [c for c in (x.strip() for x in f) if c in store.at]
    with open(a.val_ids) as f:
        ids = [x.strip() for x in f if x.strip()]
    conf = dict(strides=[int(s) for s in a.strides.split(",")], latent=a.latent, width=a.width, depth=a.depth)
    old = torch.load(a.decoder_of, map_location=dev, weights_only=False) if a.decoder_of else None
    conf = old["conf"] if old else conf
    ae = Auto30(**conf).to(dev)
    fr = torch.from_numpy(np.concatenate([store.get(c) for c in random.sample(clips, min(1500, len(clips)))])).double()
    ae.mean.copy_(fr.mean(0).float())
    for g in GROUPS.values():
        ae.std[g] = fr.std(0)[g].mean().float()
    w = torch.ones(DIM, device=dev)
    for g, v in WEIGHT.items():
        w[GROUPS[g]] = v
    w = w / w.mean()
    if old:
        ae.load_state_dict(old["ema"])
        ae.enc.requires_grad_(False)
    ema = copy.deepcopy(ae).requires_grad_(False)
    opt = torch.optim.AdamW([p for p in ae.parameters() if p.requires_grad], lr=a.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    print(f"{len(clips)} clips, {sum(store.at[c][2] for c in clips) / 108000:.1f} h; {sum(p.numel() for p in ae.parameters()) / 1e6:.1f} M "
          f"parameters; {a.latent * 30 / ae.patch:.0f} numbers per second", flush=True)
    loader = DataLoader(Windows(store, clips, a.frames, a.steps * a.batch), a.batch, num_workers=a.workers,
                        worker_init_fn=seed_worker, pin_memory=dev.type == "cuda")
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    t0, acc = time.time(), np.zeros(4)
    for step, x in enumerate(loader, 1):
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / a.warmup) * (0.05 + 0.475 * (1 + math.cos(math.pi * step / a.steps)))
        x = x.to(dev, non_blocking=True)
        with torch.autocast(**amp):
            m, logv = ae.moments(x)
            y = ae.dec((m + torch.randn_like(m) * (0.5 * logv).exp()).transpose(1, 2)).transpose(1, 2).float()
        rec = (F.smooth_l1_loss(y, (x - ae.mean) / ae.std, reduction="none", beta=0.1) * w).mean()
        way = (route(y * ae.std + ae.mean) - route(x)).abs().mean()
        m, logv = m.float(), logv.float()
        kl = 0.5 * (m ** 2 + logv.exp() - 1 - logv).mean()
        loss = rec + a.path_weight * way + a.kl * kl
        if a.accel:
            acl = accel(y, (x - ae.mean) / ae.std, w)
            loss = loss + a.accel * acl
            acc[3] += float(acl)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ae.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for p, q in zip(ema.parameters(), ae.parameters()):
                p.lerp_(q, 1 - min(a.ema, step / (step + 10)))
        acc[:3] += [float(rec), 100 * float(way), float(kl)]
        if step % a.every == 0 or step == a.steps:
            e = score(ema, store, ids, dev)
            print(f"step {step}/{a.steps}: rec {acc[0] / a.every:.4f}, place {acc[1] / a.every:.2f} cm, kl {acc[2] / a.every:.2f}, accel {acc[3] / a.every:.4f} | val: "
                  f"joints {e[0]:.2f} cm, place {e[1]:.2f} cm, rot {e[2]:.4f}; as A + change: joints {e[3]:.2f}, place {e[4]:.2f}, "
                  f"rot {e[5]:.4f}; {a.every / (time.time() - t0):.1f} it/s", flush=True)
            torch.save(dict(ema=ema.state_dict(), conf=conf, args=vars(a), step=step, val=[float(v) for v in e]),
                       os.path.join(a.out, "last.tmp"))
            os.replace(os.path.join(a.out, "last.tmp"), os.path.join(a.out, "last.tar"))
            t0, acc = time.time(), np.zeros(4)
    print("training done", flush=True)


if __name__ == "__main__":
    main()
