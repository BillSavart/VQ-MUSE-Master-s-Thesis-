"""Fine-tune the HRVQ-VAE from a released checkpoint on extra motion data (the repo ships no VQ-VAE trainer).

    HF_HOME=checkpoint_dir/hf_cache PYTHONPATH=. python train_vq_finetune.py \
        --vq-config configs/residual_vqvae_hml.yaml --init checkpoint_dir/humanml3d/vq/<name>/model/net_best_fid.tar \
        --name <new name> --mode decoder|all --train-a a.jsonl --train-b b.jsonl --val x=x.jsonl --val y=y.jsonl

Motion lists (JSON lines): {"path": .npy, "key": null for a plain (T, 263) array, or "source"/"target" for an edit
pair's dict, "frames": T}. Features are normalized with the transformer's mean/std (datasets/meta_data), as the
VQ-VAE sees them in VQ-MUSE.

Training: each batch is half group A (--train-a, e.g. the data the VQ-VAE was trained on, so it does not forget it)
and half group B (--train-b, the new data). The window length is drawn per batch from --windows (frames, multiples
of 32) with batch size --frames-per-batch // window; a motion longer than the window is cropped at random, a shorter
one is zero-padded and masked. Loss as in MoMask's RVQ trainer with the config's weights: smooth L1 on the features
+ lambda_expicit x smooth L1 on the local joint positions (features 4:67) + lambda_commit x commitment.
  --mode decoder   only the decoder learns; encoder and codebooks stay as they are, so the codes of every motion are
                   unchanged and a transformer trained on them still fits
  --mode all       encoder, decoder and the EMA codebooks all adapt (codes change: retrain the transformer)
  --mode cont      no quantization: encoder and decoder learn to reconstruct through the continuous latent (the
                   encoder output), for models that edit in that latent (a continuous editor needs no codes). The
                   codebooks are kept but no longer match the encoder: do not use the result for token models
  --mode cont-decoder  as cont with the encoder frozen: the latent stays the one the quantizer was fitted to
  --latent-noise s  (cont modes) Gaussian noise of s x the batch latent std added before decoding, so the decoder
                   also decodes latents a little off the encoder's (an editor's outputs are)
In the cont modes the reported errors are through the continuous latent.

Every --eval-every steps: mean joint position error (cm, the 21 root-relative joints of features 4:67) of each
--val list, whole motions encoded and decoded one at a time. net_best.tar keeps the step with the lowest error on
--select (a --val name) whose error on each --guard list is at most the initial error + --guard-cm. Writes
checkpoint_dir/humanml3d/vq/<name>/model/{net_best.tar, net_last.tar} ({"vq_model": state dict, "ep": step}), the
VQ config with exp.name = <name> next to them, and log.jsonl.
"""
import argparse
import json
import os
import random
import time
from os.path import join as pjoin

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset, Sampler

from configs.load_config import load_config
from SnapMogen_model.vq.rvq_model import HRVQVAE


def read_list(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_motion(row):
    if row["key"] is None:
        return np.load(row["path"]).astype(np.float32)
    return np.load(row["path"], allow_pickle=True).item()[row["key"]].astype(np.float32)


class Windows(Dataset):
    """Items are (row index, window length): a random window, zero-padded to the window, and its valid length."""

    def __init__(self, rows, mean, std):
        self.rows, self.mean, self.std = rows, mean, std

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        i, window = key
        m = (load_motion(self.rows[i]) - self.mean) / self.std
        m = m[:len(m) // 4 * 4]
        if len(m) > window:
            s = random.randint(0, len(m) - window)
            m = m[s:s + window]
        n = len(m)
        if n < window:
            m = np.concatenate([m, np.zeros((window - n, m.shape[1]), np.float32)])
        return torch.from_numpy(m), n


class HalfHalf(Sampler):
    """Endless batches: half from group A, half from group B (row indices), one window length per batch."""

    def __init__(self, n_a, n_b, windows, weights, frames_per_batch, seed):
        self.n_a, self.n_b = n_a, n_b
        self.windows, self.weights = windows, np.asarray(weights, float) / np.sum(weights)
        self.frames_per_batch = frames_per_batch
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        while True:
            w = int(self.rng.choice(self.windows, p=self.weights))
            b = max(2, self.frames_per_batch // w) // 2
            a = self.rng.integers(0, self.n_a, b)
            bb = self.rng.integers(0, self.n_b, b) + self.n_a
            yield [(int(i), w) for i in np.concatenate([a, bb])]


def collate(items):
    return torch.stack([m for m, _ in items]), torch.tensor([n for _, n in items])


@torch.no_grad()
def decode_cont(vq, x, n):
    """Reconstruction through the continuous latent: encoder -> decoder, no quantizer."""
    return vq.decode(vq.encoder(vq.preprocess(x), n.clone()), n.clone())


def joint_error_cm(vq, rows, mean, std, device, cont=False):
    errs = []
    for r in rows:
        raw = load_motion(r)
        raw = raw[:len(raw) // 4 * 4]
        x = torch.from_numpy((raw - mean) / std)[None].to(device)
        n = torch.tensor([x.shape[1]], device=device)
        if cont:
            rec = decode_cont(vq, x, n)[0].cpu().numpy() * std + mean
        else:
            codes, _ = vq.encode(x, n.clone())
            rec = vq.forward_decoder(codes, n.clone())[0].cpu().numpy() * std + mean
        errs.append(np.linalg.norm((rec[:, 4:67] - raw[:, 4:67]).reshape(len(raw), 21, 3), axis=-1).mean() * 100)
    return float(np.mean(errs))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vq-config", default="configs/residual_vqvae_hml.yaml")
    p.add_argument("--init", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--mode", choices=("decoder", "all", "cont", "cont-decoder"), required=True)
    p.add_argument("--latent-noise", type=float, default=0.0, help="cont modes: noise std, x the batch latent std")
    p.add_argument("--train-a", required=True)
    p.add_argument("--train-b", required=True)
    p.add_argument("--val", action="append", default=[], help="name=list.jsonl (repeatable)")
    p.add_argument("--select", required=True, help="--val name whose error picks net_best.tar")
    p.add_argument("--guard", action="append", default=[], help="--val name that must not get worse (repeatable)")
    p.add_argument("--guard-cm", type=float, default=0.2)
    p.add_argument("--meta-dir", default="datasets/meta_data")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--windows", default="128,256,512")
    p.add_argument("--window-weights", default="0.5,0.3,0.2")
    p.add_argument("--frames-per-batch", type=int, default=32768)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--min-frames", type=int, default=8, help="drop training motions shorter than this (a motion "
                   "under 4 frames has no token and makes the loss NaN)")
    p.add_argument("--ema-count", type=float, default=10.0, help="--mode all: initial EMA use count per code")
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    cfg = load_config(args.vq_config)
    vq = HRVQVAE(cfg, cfg.data.dim_pose, cfg.model.down_t, cfg.model.stride_t, cfg.model.width, cfg.model.depth,
                 cfg.model.dilation_growth_rate, cfg.model.vq_act, cfg.model.use_attn, cfg.model.vq_norm)
    ckpt = torch.load(args.init, map_location="cpu", weights_only=True)
    vq.load_state_dict(ckpt["vq_model"] if "vq_model" in ckpt else ckpt["model"])
    vq.to(device)
    mean = np.load(pjoin(args.meta_dir, "mean.npy")).astype(np.float32)
    std = np.load(pjoin(args.meta_dir, "std.npy")).astype(np.float32)

    out_dir = pjoin(cfg.exp.root_ckpt_dir, cfg.data.name, "vq", args.name, "model")
    os.makedirs(out_dir, exist_ok=True)
    new_cfg = OmegaConf.load(args.vq_config)
    new_cfg.exp.name = args.name
    OmegaConf.save(new_cfg, pjoin(out_dir, "..", f"{args.name}.yaml"))

    cont = args.mode.startswith("cont")
    if args.mode in ("decoder", "cont-decoder"):
        params = list(vq.decoder.parameters())
        for m in (vq.encoder, vq.quantizer):
            for q in m.parameters():
                q.requires_grad_(False)
    elif args.mode == "cont":
        params = list(vq.encoder.parameters()) + list(vq.decoder.parameters())
        for q in vq.quantizer.parameters():
            q.requires_grad_(False)
    else:
        params = [q for q in vq.parameters() if q.requires_grad]
        # The checkpoint holds the codebook but not its EMA statistics (plain attributes, init=False), so the
        # first training step would re-initialise the codebook from one batch. Start the EMA from the loaded
        # codebook instead, with --ema-count uses per code (about one batch's tokens per code).
        qz = vq.quantizer
        qz.code_count = torch.full((qz.nb_code,), args.ema_count, device=device)
        qz.code_sum = qz.codebook.clone() * args.ema_count
        qz.init = True

    def set_train():
        vq.train()
        if args.mode in ("decoder", "cont-decoder"):  # frozen parts: no dropout, no EMA codebook update
            vq.encoder.eval()
            vq.quantizer.eval()

    rows_a, rows_b = read_list(args.train_a), read_list(args.train_b)
    for name, rows in (("A", rows_a), ("B", rows_b)):
        n = len(rows)
        rows[:] = [r for r in rows if r["frames"] >= args.min_frames]
        print(f"group {name}: {len(rows)} motions ({n - len(rows)} under {args.min_frames} frames dropped)")
    vals = {}
    for spec in args.val:
        name, path = spec.split("=", 1)
        vals[name] = read_list(path)
    windows = [int(w) for w in args.windows.split(",")]
    sampler = HalfHalf(len(rows_a), len(rows_b), windows, [float(w) for w in args.window_weights.split(",")],
                       args.frames_per_batch, args.seed)
    loader = iter(DataLoader(Windows(rows_a + rows_b, mean, std), batch_sampler=sampler, num_workers=args.workers,
                             collate_fn=collate, pin_memory=True, persistent_workers=True))
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=float(cfg.training.weight_decay))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + np.cos(np.pi * min(s, args.steps) / args.steps)))
    lam_exp, lam_commit = float(cfg.training.lambda_expicit), float(cfg.training.lambda_commit)
    log = open(pjoin(out_dir, "..", "log.jsonl"), "a", encoding="utf-8")

    def evaluate(step):
        vq.eval()
        with torch.no_grad():
            row = {"step": step, **{k: round(joint_error_cm(vq, v, mean, std, device, cont), 3) for k, v in vals.items()}}
        set_train()
        return row

    first = evaluate(0)
    print(json.dumps(first), flush=True)
    log.write(json.dumps(first) + "\n")
    best = None
    set_train()
    skipped = 0
    t0, run = time.time(), {"rec": 0.0, "exp": 0.0, "commit": 0.0, "n": 0}
    for step in range(1, args.steps + 1):
        x, n = next(loader)
        x, n = x.to(device, non_blocking=True), n.to(device)
        mask = (torch.arange(x.shape[1], device=device)[None] < n[:, None]).float().unsqueeze(-1)
        if cont:
            lat = vq.encoder(vq.preprocess(x), n.clone())
            # decode() zeroes the padding in place: give it a tensor of its own
            lat = lat + args.latent_noise * lat.detach().std() * torch.randn_like(lat) if args.latent_noise > 0 else lat.clone()
            pred, commit = vq.decode(lat, n.clone()), torch.zeros((), device=device)
        else:
            pred, commit, _ = vq(x, n.clone())
        denom = mask.sum() * x.shape[-1]
        rec = (F.smooth_l1_loss(pred, x, reduction="none") * mask).sum() / denom
        exp = (F.smooth_l1_loss(pred[..., 4:67], x[..., 4:67], reduction="none") * mask).sum() / (mask.sum() * 63)
        loss = rec + lam_exp * exp + (lam_commit * commit if args.mode == "all" else 0.0)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            skipped += 1
            print(f"step {step}: loss not finite, skipped ({skipped} so far)", flush=True)
            sched.step()
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        run["rec"] += float(rec)
        run["exp"] += float(exp)
        run["commit"] += float(commit)
        run["n"] += 1
        if step % 200 == 0:
            print(f"step {step}: rec {run['rec'] / run['n']:.4f} exp {run['exp'] / run['n']:.4f} "
                  f"commit {run['commit'] / run['n']:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{(time.time() - t0) / step:.3f} s/step", flush=True)
            run = {"rec": 0.0, "exp": 0.0, "commit": 0.0, "n": 0}
        if step % args.eval_every == 0 or step == args.steps:
            row = evaluate(step)
            ok = all(row[g] <= first[g] + args.guard_cm for g in args.guard)
            row["guard_ok"] = ok
            if ok and (best is None or row[args.select] < best[args.select]):
                best = row
                torch.save({"vq_model": vq.state_dict(), "ep": step}, pjoin(out_dir, "net_best.tar"))
                row["saved_best"] = True
            torch.save({"vq_model": vq.state_dict(), "ep": step}, pjoin(out_dir, "net_last.tar"))
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
    print("best", json.dumps(best), "skipped steps", skipped)


if __name__ == "__main__":
    main()
