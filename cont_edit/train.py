"""Train the continuous residual editor (cont_edit/model.py) on VQ-MUSE's edit pairs.

    python cont_edit/train.py --cfg <train_vqmotion_*.yaml> --out <dir> [--epochs 30]

The frozen VQ-VAE of the config gives the continuous latents (f_hat, T/4 x 512) of source A and target B; the frozen
T5 of the config encodes the instruction. Only edit items are used (has_source); with data.target_warp_dir set, B is
on A's timeline (dataset/target_warp.py) and z_src is A's latent itself, otherwise A's latent is stretched linearly to
B's length (as VQ-MUSE's source canvas). training.recon_prob items keep A ("Keep the motion unchanged.").
Checkpoints: <out>/latest.tar (with optimizer), <out>/best.tar (EMA weights, lowest val flow loss on the val edits).
"""
import argparse
import copy
import math
import os
import random
import sys
import time
from os.path import join as pjoin

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

from configs.load_config import load_config  # noqa: E402
from utils.get_opt import get_opt  # noqa: E402
from dataset.HumanML3D_dataset import HML3DMotionEditDataset, RECON_TEXTS, WARP_SLOT, make_collate_fn_dynamic  # noqa: E402
from evaluator.eval_MotionEditing_HumanML3D import load_mean_std, load_vq_model  # noqa: E402
from SnapMogen_model.encode_text import T5TextEncoder  # noqa: E402
from cont_edit.model import ContEditor, encode_latent, linear_positions, resample_batch, sample_at  # noqa: E402

LATENT = "quant"  # set from the config in main()


def build_opt(cfg, device):
    opt = get_opt(pjoin(cfg.exp.root_ckpt_dir, cfg.data.name, "Comp_v6_KLD005", "opt.txt"), device)
    opt.root_dir = cfg.data.root_dir
    opt.max_motion_length = cfg.data.max_motion_length
    opt.unit_length = cfg.data.unit_length
    opt.motion_dir = pjoin(cfg.data.root_dir, "HumanML3D", "new_joint_vecs")
    opt.joint_dir = pjoin(cfg.data.root_dir, "HumanML3D", "new_joints")
    opt.text_dir = pjoin(cfg.data.root_dir, "HumanML3D", "texts")
    opt.motionfix_start_id = getattr(cfg.data, "motionfix_start_id", 400000)
    opt.dynamic_length = True
    opt.min_motion_length = int(getattr(cfg.data, "min_motion_length", 40))
    opt.warp_dir = None
    opt.target_warp_dir = getattr(cfg.data, "target_warp_dir", None)
    opt.synth_target_dir = getattr(cfg.data, "synth_target_dir", None)  # 12-11 compose_target.py
    opt.target_warp_smooth = int(getattr(cfg.data, "target_warp_smooth", 9))
    return opt


class BucketBatches:
    """Batches of similar length (at most batch_size items and max_frames padded frames), reshuffled every epoch."""

    def __init__(self, frames, indices, batch_size, max_frames, multiple=32, shuffle=True, seed=0):
        self.frames, self.indices = np.asarray(frames), np.asarray(indices)
        self.batch_size, self.max_frames, self.multiple = batch_size, max_frames, multiple
        self.shuffle, self.rng = shuffle, random.Random(seed)
        self.fixed = None if shuffle else self._group(self.indices)

    def _group(self, idx):
        batches, chunk = [], self.batch_size * 100
        for s in range(0, len(idx), chunk):
            part = idx[s:s + chunk]
            part = part[np.argsort(self.frames[part], kind="stable")]
            cur, cur_max = [], 0
            for i in part:
                f = int(math.ceil(self.frames[i] / self.multiple) * self.multiple)
                new_max = max(cur_max, f)
                if cur and (len(cur) >= self.batch_size or new_max * (len(cur) + 1) > self.max_frames):
                    batches.append(cur)
                    cur, new_max = [], f
                cur.append(int(i))
                cur_max = new_max
            if cur:
                batches.append(cur)
        if self.shuffle:
            self.rng.shuffle(batches)
        return batches

    def __iter__(self):
        if self.fixed is not None:
            return iter(self.fixed)
        idx = self.indices.copy()
        self.rng.shuffle(idx)
        return iter(self._group(idx))

    def __len__(self):
        return len(self.fixed) if self.fixed is not None else len(self._group(self.indices))


def length_mask(lens, T):
    return (torch.arange(T, device=lens.device)[None] < lens[:, None]).float()


@torch.no_grad()
def batch_latents(vq, batch, device, unit):
    """-> z_src on the target timeline (N, T', C), z_tgt (N, T', C), mask (N, T'), captions."""
    caption, src, tgt, m_len, _, src_len = batch[:6]
    src, tgt = src.to(device).float(), tgt.to(device).float()
    m_len, src_len = m_len.to(device).long(), src_len.to(device).long()
    z_s = encode_latent(vq, src, src_len, LATENT)
    z_t = encode_latent(vq, tgt, m_len, LATENT)
    nt, ns = m_len // unit, src_len // unit
    T = int(nt.max())
    mask = length_mask(nt, T)
    z_s = resample_batch(z_s, ns, nt, T) * mask[..., None]
    z_t = z_t[:, :T] * mask[..., None]
    return z_s, z_t, mask, list(caption)



@torch.no_grad()
def batch_latents_w(vq, batch, device, unit):
    """Warp head: A's latent on its own timeline, B's on its own; DTW position in A's steps for every output step
    (uniform stretch where an item has no DTW match); z_src = A read at those positions (teacher forcing)."""
    caption, src, tgt, m_len, _, src_len = batch[:6]
    src, tgt = src.to(device).float(), tgt.to(device).float()
    m_len, src_len = m_len.to(device).long(), src_len.to(device).long()
    z_a = encode_latent(vq, src, src_len, LATENT)
    z_t = encode_latent(vq, tgt, m_len, LATENT)
    nt, ns = m_len // unit, src_len // unit
    T = int(nt.max())
    mask = length_mask(nt, T)
    lin = linear_positions(ns, nt, T)
    pos, has_w = lin, torch.zeros(len(caption), dtype=torch.bool, device=device)
    if len(batch) > WARP_SLOT and torch.is_tensor(batch[WARP_SLOT]) and batch[WARP_SLOT].dim() == 2:
        w = batch[WARP_SLOT].to(device).float()  # (N, frames): A frame matched by each frame of B, -1 = none
        has_w = w[:, 0] >= 0
        if w.shape[1] < T * unit:
            w = torch.cat([w, w[:, -1:].expand(-1, T * unit - w.shape[1])], 1)
        p = (w[:, :T * unit].reshape(len(caption), T, unit).mean(-1) - (unit - 1) / 2) / unit
        p = torch.minimum(p.clamp(min=0), (ns - 1).clamp(min=0)[:, None].float())
        p = torch.cummax(p, -1).values
        pos = torch.where(has_w[:, None], p, lin)
    z_src = sample_at(z_a, pos, ns) * mask[..., None]
    z_t = z_t[:, :T] * mask[..., None]
    return z_src, z_t, mask, list(caption), (z_a, ns, nt, pos * mask, has_w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", help="start from the EMA weights (and latent scales) of this checkpoint with a new "
                    "optimizer and schedule (fine-tuning); ignored when --out already has a latest.tar")
    ap.add_argument("--train-split", default=None, help="default: <root>/HumanML3D/train.txt")
    ap.add_argument("--val-split", default=None, help="default: <root>/HumanML3D/val.txt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-frames", type=int, default=14336)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--recon-prob", type=float, default=0.05)
    ap.add_argument("--text-drop", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (tests)")
    ap.add_argument("--val-batches", type=int, default=0, help="limit the val pass (tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warp-head", type=int, default=0,
                    help="12-12: layers of the warp head (0 = none): predict where to read A for every output step, "
                         "trained on DTW matches (--warp-dir); the target is then B on its own timeline")
    ap.add_argument("--warp-dir", default=None, help="warp_labels.py output for every training pair (timing pairs too)")
    ap.add_argument("--warp-weight", type=float, default=1.0)
    ap.add_argument("--own-warp", type=float, default=0.0,
                    help="12-15 share of the items whose A is read along the EMA warp head's own prediction, as at test "
                         "time, instead of the DTW match (which looks at B); 0 = always the match")
    ap.add_argument("--mask-head", type=int, default=0,
                    help="layers of the edit-region head (0 = none): per-step logit of where B departs from A")
    ap.add_argument("--mask-weight", type=float, default=0.1)
    ap.add_argument("--contrast", type=float, default=0.0,
                    help="12-15 weight of the instruction contrast (EditAnimate, arXiv 2612.15464; 0 = off): each item "
                         "and its no-edit twin (a keep-unchanged instruction) denoised from one shared high-noise input, see "
                         "ContEditor.contrast_loss")
    ap.add_argument("--contrast-frac", type=float, default=0.5, help="share of the items that get a twin per step")
    ap.add_argument("--contrast-tmax", type=float, default=0.2, help="twins at t ~ U(0, tmax) (t = 0 is pure noise)")
    ap.add_argument("--text-dir", help="read the instructions from this texts/ folder instead of the data root's (e.g. "
                    "extra wordings of the training instructions; one line is drawn per item and epoch)")
    ap.add_argument("--pair", type=float, default=0.0,
                    help="12-15 weight of the caption pair loss (MinPair, arXiv 2611.32549; 0 = off) against the "
                         "instruction of another edit of the same source (dataset same-source negatives), see "
                         "ContEditor.pair_loss; MinPair uses 0.05")
    ap.add_argument("--pair-frac", type=float, default=1 / 3, help="at most this share of a batch gets a pair")
    ap.add_argument("--pair-tau", type=float, default=0.1)
    ap.add_argument("--pair-inbatch", action="store_true",
                    help="items without another edit of the same source (all MotionFix items) take the instruction "
                         "of another item of the batch as the negative; same-source items are picked first")
    ap.add_argument("--size-power", type=float, default=0.0,
                    help="12-16 weight each item's flow loss by (size of its edit)^-power, see ContEditor.size_weight "
                         "(0 = off; 2 = relative error). The val loss that picks best.tar uses it too")
    ap.add_argument("--t-dist", choices=("logit", "uniform"), default="logit", help="12-16 noise levels of the flow loss")
    ap.add_argument("--delta-dims", type=int, default=0,
                    help="12-16 run the flow in this many principal directions of the training edits, each at unit "
                         "variance (0 = all latent channels with one scalar std)")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    cfg = load_config(args.cfg)
    global LATENT
    LATENT = getattr(cfg, "vq_latent", "quant")  # quant (codes) or cont (encoder output), see encode_latent
    os.makedirs(args.out, exist_ok=True)
    mean, std = load_mean_std(cfg)
    vq, vq_cfg = load_vq_model(cfg, device)
    vq.eval().requires_grad_(False)
    unit = int(cfg.data.unit_length)
    t5 = T5TextEncoder(device, local_files_only=False, from_pretrained=cfg.text_embedder.version,
                       model_max_length=cfg.data.max_text_length)

    opt = build_opt(cfg, device)
    if args.text_dir:
        opt.text_dir = args.text_dir
    if args.warp_head:
        # B stays on its own timeline; the DTW match comes with every training item (dataset slot WARP_SLOT)
        assert args.warp_dir, "--warp-head needs --warp-dir"
        opt.warp_dir, opt.target_warp_dir, opt.synth_target_dir = args.warp_dir, None, None
    root = pjoin(cfg.data.root_dir, "HumanML3D")
    train_ds = HML3DMotionEditDataset(opt, mean, std, args.train_split or pjoin(root, "train.txt"),
                                      use_warp=bool(opt.target_warp_dir or opt.warp_dir))
    train_ds.recon_prob = args.recon_prob
    val_opt = copy.copy(opt)
    val_opt.target_warp_dir = None
    val_opt.warp_dir = None
    val_opt.synth_target_dir = None
    val_ds = HML3DMotionEditDataset(val_opt, mean, std, args.val_split or pjoin(root, "val.txt"))
    tr_idx = np.flatnonzero(train_ds.get_task_flags())
    va_idx = np.flatnonzero(val_ds.get_task_flags())
    print(f"edit items: train {len(tr_idx)}, val {len(va_idx)}; target on A's timeline: {opt.target_warp_dir}; "
          f"warp head: {args.warp_head} layers, DTW matches {opt.warp_dir}", flush=True)

    def latents(batch):
        if args.warp_head:
            return batch_latents_w(vq, batch, device, unit)
        return batch_latents(vq, batch, device, unit) + (None,)
    collate = make_collate_fn_dynamic(int(getattr(cfg.data, "pad_multiple", 32)))
    tr_frames = [train_ds.item_frames(i) for i in range(len(train_ds))]
    va_frames = [val_ds.item_frames(i) for i in range(len(val_ds))]
    tr_batches = BucketBatches(tr_frames, tr_idx, args.batch_size, args.max_frames, seed=args.seed)
    va_batches = BucketBatches(va_frames, va_idx, args.batch_size, args.max_frames, shuffle=False)
    tr_loader = DataLoader(train_ds, batch_sampler=tr_batches, num_workers=args.workers, collate_fn=collate,
                           pin_memory=True, persistent_workers=args.workers > 0)
    va_loader = DataLoader(val_ds, batch_sampler=va_batches, num_workers=args.workers, collate_fn=collate,
                           pin_memory=True)

    model = ContEditor(latent_dim=int(vq_cfg.quantizer.code_dim),
                       d_model=args.d_model, layers=args.layers, text_dim=int(cfg.text_embedder.dim_embed),
                       text_drop=args.text_drop, warp_layers=args.warp_head, mask_layers=args.mask_head,
                       delta_dims=args.delta_dims).to(device)
    if args.contrast > 0:  # the no-edit twins use the recon items' keep-unchanged instructions
        with torch.no_grad():
            copy_tok, copy_mask = t5.get_text_embeddings(list(RECON_TEXTS))
        copy_tok, copy_mask = copy_tok.float(), copy_mask.to(device)
    start_epoch, step, best = 0, 0, float("inf")
    latest = pjoin(args.out, "latest.tar")
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01)
    ema = None
    if os.path.exists(latest):
        ck = torch.load(latest, map_location=device)
        model.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optim"])
        ema = copy.deepcopy(model)
        ema.load_state_dict(ck["ema"])
        start_epoch, step, best = ck["epoch"] + 1, ck["step"], ck["best"]
        print(f"resumed from epoch {ck['epoch']} (step {step}, best val {best:.4f})", flush=True)
    elif args.init:
        ck = torch.load(args.init, map_location=device)
        model.load_state_dict(ck["ema"])
        ema = copy.deepcopy(model)
        print(f"initialised from {os.path.basename(os.path.dirname(args.init))} epoch {ck['epoch']}: latent std "
              f"{float(model.z_scale):.4f}, edit std {float(model.delta_scale):.4f}", flush=True)
    else:
        # data statistics from up to 40 training batches: latent scale and edit (B - A) scale
        zs, ds = [], []
        for k, batch in enumerate(tr_loader):
            z_s, z_t, mask, _, _ = latents(batch)
            m = mask.bool()
            zs.append(z_s[m].float().cpu())
            ds.append((z_t - z_s)[m].float().cpu())
            if k + 1 >= 40 or (args.max_steps and k + 1 >= 2):
                break
        model.z_scale.fill_(float(torch.cat(zs).std()))
        model.delta_scale.fill_(float(torch.cat(ds).std()))
        if args.delta_dims:
            kept = model.set_delta_basis(torch.cat(ds).to(device))
            print(f"flow in {args.delta_dims} directions of the edits, {100 * kept:.1f} % of their energy", flush=True)
        print(f"latent std {float(model.z_scale):.4f}, edit std {float(model.delta_scale):.4f}", flush=True)
        ema = copy.deepcopy(model)
    ema.requires_grad_(False)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"editor parameters: {n_param / 1e6:.1f} M", flush=True)

    steps_per_epoch = len(tr_batches)
    total = args.epochs * steps_per_epoch

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        p = min(1.0, (s - args.warmup) / max(1, total - args.warmup))
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, run_loss, n_loss = time.time(), 0.0, 0
        run_w, n_w = 0.0, 0
        run_m, n_m = 0.0, 0
        run_ic, n_ic = 0.0, 0
        run_p, n_p = 0.0, 0
        for batch in tr_loader:
            z_s, z_t, mask, captions, wx = latents(batch)
            with torch.no_grad():
                tok, tmask = t5.get_text_embeddings(captions)
            if args.own_warp > 0 and wx is not None:
                # the residual otherwise only ever sees an A aligned with B's help, which no test input has
                ema.eval()
                with torch.no_grad(), torch.autocast(**amp):
                    own = ema.warp_positions(*wx[:3], tok.float(), tmask.to(device), mask)
                z_own = sample_at(wx[0], own.float(), wx[1]) * mask[..., None]
                take = torch.rand(len(captions), device=device) < args.own_warp
                z_s = torch.where(take[:, None, None], z_own, z_s)
            for g in optim.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast(**amp):
                loss = model.loss(z_s, z_t, tok.float(), tmask.to(device), mask, size_power=args.size_power,
                                  t_dist=args.t_dist)
                if wx is not None:
                    wl = model.warp_loss(*wx[:4], wx[4], tok.float(), tmask.to(device), mask)
                    run_w, n_w = run_w + float(wl), n_w + 1
                    loss = loss + args.warp_weight * wl
                if model.mask_head is not None:
                    ml = model.mask_loss(z_s, z_t, tok.float(), tmask.to(device), mask)
                    run_m, n_m = run_m + float(ml), n_m + 1
                    loss = loss + args.mask_weight * ml
                if args.contrast > 0:
                    fm, ic = model.contrast_loss(z_s, z_t, tok.float(), tmask.to(device), mask, copy_tok, copy_mask,
                                                 t_max=args.contrast_tmax, frac=args.contrast_frac)
                    run_ic, n_ic = run_ic + float(ic), n_ic + 1
                    loss = loss + fm + args.contrast * ic
                if args.pair > 0:
                    # items with another edit of the same A (slot 7 flag, slot 6 its instruction); recon items too
                    # (their negative is their own edit instruction)
                    has = torch.as_tensor(batch[7]).bool().to(device)
                    cand = torch.nonzero(has).flatten()
                    cap = max(1, int(round(args.pair_frac * len(captions))))
                    sel = cand[torch.randperm(len(cand), device=device)[:cap]] if len(cand) else cand
                    negs = [batch[6][i] for i in sel.tolist()]
                    if args.pair_inbatch and len(sel) < cap and len(captions) > 1:
                        # 12-15: MotionFix has one target per source, so the editor can tell the edit from A alone
                        # (diagnostic: the instruction removes ~1 % of the null-text error there); another item's
                        # instruction is the negative for the rest
                        rest = torch.nonzero(~has).flatten()
                        rest = rest[torch.randperm(len(rest), device=device)[:cap - len(sel)]]
                        for i in rest.tolist():
                            others = [j for j in range(len(captions)) if captions[j].lower() != captions[i].lower()]
                            if others:
                                negs.append(captions[random.choice(others)])
                                sel = torch.cat([sel, torch.tensor([i], device=device)])
                    if len(sel):
                        with torch.no_grad():
                            ntok, nmask = t5.get_text_embeddings(negs)
                        pl = model.pair_loss(z_s[sel], z_t[sel], tok.float()[sel], tmask.to(device)[sel],
                                             ntok.float(), nmask.to(device), mask[sel], tau=args.pair_tau)
                        run_p, n_p = run_p + float(pl), n_p + 1
                        loss = loss + args.pair * pl
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - args.ema)
            step += 1
            run_loss, n_loss = run_loss + float(loss), n_loss + 1
            if step % 200 == 0 or (args.max_steps and step <= 3):
                print(f"epoch {epoch} step {step}/{total}: loss {run_loss / n_loss:.4f}, lr {lr_at(step):.2e}, "
                      f"{n_loss / (time.time() - t0):.2f} it/s" + (f", warp {run_w / n_w:.4f}" if n_w else "")
                      + (f", mask {run_m / n_m:.4f}" if n_m else "") + (f", ic {run_ic / n_ic:.4f}" if n_ic else "")
                      + (f", pair {run_p / n_p:.4f}" if n_p else ""),
                      flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        # validation: flow loss of the EMA weights on the val edits with fixed noise
        rng_state = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if device.type == "cuda" else None)
        torch.manual_seed(1234)
        ema.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for k, batch in enumerate(va_loader):
                z_s, z_t, mask, captions, wx = latents(batch)
                tok, tmask = t5.get_text_embeddings(captions)
                with torch.autocast(**amp):
                    l = ema.loss(z_s, z_t, tok.float(), tmask.to(device), mask, size_power=args.size_power,
                                  t_dist=args.t_dist)
                vl, vn = vl + float(l) * len(captions), vn + len(captions)
                if args.val_batches and k + 1 >= args.val_batches:
                    break
        torch.set_rng_state(rng_state[0])
        if rng_state[1] is not None:
            torch.cuda.set_rng_state_all(rng_state[1])
        vl /= max(vn, 1)
        is_best = vl < best
        best = min(best, vl)
        print(f"epoch {epoch} done: train loss {run_loss / max(n_loss, 1):.4f}, val loss {vl:.4f}"
              f"{' (best)' if is_best else ''}, {(time.time() - t0) / 60:.1f} min", flush=True)
        meta = dict(args=vars(args), cfg=os.path.abspath(args.cfg), epoch=epoch, step=step, val=vl)
        if is_best:
            torch.save(dict(ema=ema.state_dict(), **meta), pjoin(args.out, "best.tar"))
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), optim=optim.state_dict(), best=best, **meta),
                   latest + ".tmp")
        os.replace(latest + ".tmp", latest)
        if args.max_steps and step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
