"""Edits of the rot30 editor: <out>/cfg<c>_st<s>/seed<k>/<id>.npy, (T, 269) at B's length.

    python cont_edit/r30_sample.py --ckpt <best.tar> --store <dir> --texts <dir> --ids <file> --out <dir> \
        --cfg 1.5,2.5 --strength 0.5,1 --seeds 1 [--average 4]
Strengths share the sampled change. --average n: mean change of n samples.
"""
import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from cont_edit.r30 import EditPairs, R30Editor, Store, TextBank, collate, finish  # noqa: E402
from SnapMogen_model.encode_text import T5TextEncoder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--parts", default="bones,motionfix")
    ap.add_argument("--texts", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", default="2.5")
    ap.add_argument("--strength", default="1")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=0, help="first seed")
    ap.add_argument("--average", type=int, default=1)
    ap.add_argument("--smooth", type=int, default=7)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    dev = torch.device(args.device)
    ck = torch.load(args.ckpt, map_location=dev)
    model = R30Editor(**ck["conf"]).to(dev).eval()
    model.load_state_dict(ck["ema"])
    data = EditPairs(Store(args.store, args.parts.split(",")), [x.strip() for x in open(args.ids) if x.strip()],
                     args.texts, model.patch, min_frames=2)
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
        for d in dirs.values():
            os.makedirs(d, exist_ok=True)
        for k in range(args.seeds):
            gen = torch.Generator(dev).manual_seed(1000 * (args.seed0 + k) + 7)
            for idx, x in zip(chunks, DataLoader(data, batch_sampler=chunks, collate_fn=collate)):
                cap, a, _, m, n = x
                mask = (torch.arange(a.shape[1] // model.patch)[None] < (m // model.patch)[:, None]).float().to(dev)
                tok, tm = bank(cap)
                with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                    ch = sum(model.sample(a.to(dev), tok, tm, mask, args.steps, c, gen) for _ in range(args.average))
                ch = (ch / args.average).float().cpu().numpy()
                for j, i in enumerate(idx):
                    t = int(n[j])
                    for s in sts:
                        np.save(os.path.join(dirs[s, k], data.ids[i] + ".npy"), finish(a[j, :t].numpy(), ch[j, :t], s, args.smooth))
    print(f"{len(data)} edits, {len(sts)} strengths, {args.seeds} seeds -> {args.out}")


if __name__ == "__main__":
    main()
