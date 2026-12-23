"""Edits of the rot30 editor: <out>/cfg<c>_st<s>/seed<k>/<id>.npy, (T, 269) at B's length.

    python cont_edit/r30_sample.py --ckpt <best.tar> --store <dir> --texts <dir> --ids <file> --out <dir> \
        --cfg 1.5,2.5 --strength 0.5,1 --seeds 1 [--average 4]
Strengths share the sampled change. --average n: mean change of n samples.
--lengths: the output's frames per edit, e.g. predicted ones, or "a" for A's own; default: B's (what the benchmarks give).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from cont_edit.r30 import DIM, EditPairs, R30Editor, Store, TextBank, collate, finish, read_at, time_shift  # noqa: E402
from SnapMogen_model.encode_text import T5TextEncoder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--parts", default="bones,motionfix")
    ap.add_argument("--texts", required=True)
    ap.add_argument("--own-texts", action="store_true", help="read --texts even if the model was trained with --test-texts")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", default="2.5")
    ap.add_argument("--strength", default="1")
    ap.add_argument("--strength-in", choices=["motion", "latent"], default="motion",
                    help="scale the decoded change, or the change in the auto-encoder's space before decoding")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=0, help="first seed")
    ap.add_argument("--average", type=int, default=1)
    ap.add_argument("--lengths", help="jsonl of {id, frames}, or a")
    ap.add_argument("--smooth", type=int, default=7)
    ap.add_argument("--also-own-route", action="store_true", help="models with place channels: the same samples once more "
                    "without using those channels, in <setting>_ownroute")
    ap.add_argument("--warp-gamma", type=float, default=1.0, help="timing head: 0 = A stretched uniformly, 1 = its path")
    ap.add_argument("--oracle-warp", action="append", default=[], metavar="DIR=SCALE",
                    help="12-21 diagnostic, never for a reported edit: read A along these DTW paths of A and B (warp_labels.py, "
                    "as in training) instead of the timing head's, i.e. a perfect timing head; items without a path keep the head's")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    dev = torch.device(args.device)
    ck = torch.load(args.ckpt, map_location=dev)
    model = R30Editor(**ck["conf"]).to(dev).eval()
    model.load_state_dict(ck["ema"])
    texts = (not args.own_texts and ck["args"].get("test_texts")) or args.texts  # a model trained on expanded instructions reads them expanded
    print(f"instructions from {texts}", flush=True)
    data = EditPairs(Store(args.store, args.parts.split(",")), [x.strip() for x in open(args.ids) if x.strip()],
                     texts, model.patch, min_frames=2)
    if args.lengths == "a":
        data.length = {i: data.store.frames(i)[0] for i in data.ids}
    elif args.lengths:
        with open(args.lengths) as f:
            rows = {r["id"]: r["frames"] for r in map(json.loads, f)}
        data.length = {i: rows[i] for i in data.ids}  # an edit without a length is an error
    if model.warp is not None:
        data.timing = []  # also gives A on its own timeline
        if args.oracle_warp:
            data.timing = [(d, float(sc)) for d, sc in (x.rsplit("=", 1) for x in args.oracle_warp)]
    data.text = {i: v[:1] for i, v in data.text.items()}  # the benchmark's own wording: the first line
    order = sorted(range(len(data)), key=data.frames)
    chunks = [order[s:s + args.batch] for s in range(0, len(order), args.batch)]
    t5 = T5TextEncoder(dev, local_files_only=False, from_pretrained=ck["args"]["text_model"],
                       model_max_length=ck["args"]["text_len"])
    bank = TextBank(t5, data.captions(), dev)
    del t5
    sts = [float(s) for s in args.strength.split(",")]
    for c in [float(x) for x in args.cfg.split(",")]:
        dirs = {(s, k): os.path.join(args.out, f"cfg{c:g}_st{s:g}", f"seed{k}") for s in sts for k in range(args.seeds)}
        if args.also_own_route:
            dirs.update({(s, k, "own"): os.path.join(args.out, f"cfg{c:g}_st{s:g}_ownroute", f"seed{k}") for s, k in list(dirs)})
        for d in dirs.values():
            os.makedirs(d, exist_ok=True)
        for k in range(args.seeds):
            gen = torch.Generator(dev).manual_seed(1000 * (args.seed0 + k) + 7)
            for idx, x in zip(chunks, DataLoader(data, batch_sampler=chunks, collate_fn=collate)):
                cap, a, _, m, n = x[:5]
                mask = (torch.arange(a.shape[1] // model.patch)[None] < (m // model.patch)[:, None]).float().to(dev)
                tok, tm = bank(cap)
                shift = None
                if model.warp is not None and (args.warp_gamma != 0 or model.in_shift is not None):
                    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"), torch.no_grad():
                        src, nd = x[6].to(dev), n.to(dev)
                        pos = model.path(a.to(dev), src, nd, tok, tm, mask)
                        if args.oracle_warp:  # x[7], x[8]: the DTW path and whether the item has one
                            pos = torch.where(x[8].to(dev)[:, None] > 0, x[7].to(dev)[:, :pos.shape[1]].to(pos.dtype), pos)
                    lin = torch.minimum(torch.arange(pos.shape[1], device=dev)[None] * ((src - 1) / (nd - 1).clamp(min=1))[:, None],
                                        (src[:, None] - 1).float())
                    pos = lin + args.warp_gamma * (pos - lin)
                    a = read_at(x[5].to(dev), pos, nd).cpu()
                    if model.in_shift is not None:
                        shift = time_shift(pos, src, nd, model.patch)
                with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                    scales = sts if args.strength_in == "latent" else [1.0]
                    ch = [model.sample(a.to(dev), tok, tm, mask, args.steps, c, gen, scales, shift) for _ in range(args.average)]
                ch = [(sum(x) / args.average).float().cpu().numpy() for x in zip(*ch)]
                for j, i in enumerate(idx):
                    t = int(n[j])
                    for q, s in enumerate(sts):
                        d, rest = (ch[q], 1.0) if args.strength_in == "latent" else (ch[0], s)
                        np.save(os.path.join(dirs[s, k], data.ids[i] + ".npy"), finish(a[j, :t].numpy(), d[j, :t], rest, args.smooth))
                        if args.also_own_route:
                            np.save(os.path.join(dirs[s, k, "own"], data.ids[i] + ".npy"), finish(a[j, :t].numpy(), d[j, :t, :DIM], rest, args.smooth))
    print(f"{len(data)} edits, {len(sts)} strengths, {args.seeds} seeds -> {args.out}")


if __name__ == "__main__":
    main()
