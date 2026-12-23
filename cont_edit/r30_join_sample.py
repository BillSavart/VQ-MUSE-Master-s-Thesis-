"""Can an editor change one part of the time only? Test edits joined from two recorded ones (r30_join.py), each given as
"both", "first only" and "second only", in a wording of the training and in one kept for tests, and the two halves alone.

    python cont_edit/r30_join_sample.py --ckpt <last.tar> --store <dir> --texts <dir> --ids <file> --out <dir> --count 600
Writes <out>/rot30/<h1|h2>/<condition>/seed<k>/<id of the recorded edit>.npy, the halves cut at the target's seam, to be
scored against the recorded targets like any other output; <out>/h1.txt and h2.txt, the ids; <out>/change.jsonl, distances per
half ("alone_window": the alone output inside the window of a short joined edit) (mean joint distance relative to the root, cm): output - A (to_a), output - this condition's target (to_goal, for a half
that must stay: the recorded A itself), A read uniformly - that target (a_to_goal), recorded A - recorded B (a_to_b).
Models with a timing head read A along its path, as in r30_sample.py.
--held: "first only" and "second only" in each of the five wordings of r30_words.HELD_OUT (conditions first_new, first_new1, ...
first_new4; first_new is the same as without --held) and the halves alone.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from cont_edit.r30 import GROUPS, R30Editor, Store, TextBank, captions_of, collate, finish, pad_to, read_at, stretch, time_shift  # noqa: E402
from cont_edit.r30_join import KINDS, NEW_WORDS, build, choose, measured, sentence  # noqa: E402
from cont_edit.r30_words import HELD_OUT, fill  # noqa: E402


def far(x, y):
    p, q = (np.concatenate([v[:, GROUPS["root_y"]], v[:, GROUPS["pos"]]], 1) for v in (x, y))
    return float(100 * np.linalg.norm((p - q)[:, 1:].reshape(len(p), 21, 3), axis=-1).mean())


def main():
    ap = argparse.ArgumentParser()
    for name in ("ckpt", "store", "texts", "ids", "out"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--parts", default="bones")
    ap.add_argument("--count", type=int, default=600)
    ap.add_argument("--rows", help="json lines {id, first, second}: these joined edits instead of drawing --count of them")
    ap.add_argument("--held", action="store_true")
    ap.add_argument("--choice-seed", type=int, default=11, help="which edits are joined: the same for every model")
    ap.add_argument("--cfg", type=float, default=2.5)
    ap.add_argument("--strength", type=float, default=0.7)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    dev = torch.device(args.device)
    store = Store(args.store, args.parts.split(","))
    ids = [x.strip() for x in open(args.ids) if x.strip()]
    if args.rows:
        with open(args.rows) as f:
            rows = [json.loads(x) for x in f]
    else:
        rows = choose(store, [i for i in ids if i in store.pairs], args.count, seed=args.choice_seed, every=True)
    print(f"{len(rows)} joined edits", flush=True)
    os.makedirs(args.out, exist_ok=True)
    for h, w in (("h1", "first"), ("h2", "second")):
        with open(os.path.join(args.out, h + ".txt"), "w") as f:
            f.writelines(r[w] + "\n" for r in rows)

    items = []  # condition, row, caption, A on its own timeline, target, seam (None: one half alone)
    for r in rows:
        x, y = (captions_of(args.texts, r[w])[0] for w in ("first", "second"))
        for kind in KINDS[1:] if args.held else KINDS:
            a, b, cut = build(store, dict(r, kind=kind))
            if args.held:
                assert HELD_OUT[kind][0] == NEW_WORDS[kind]
                items += [(f"{kind}_new{q or ''}", r, fill(t, x, y), a, b, cut) for q, t in enumerate(HELD_OUT[kind])]
                continue
            for name, k in ((kind, 0), (kind + "_new", None)):
                items.append((name, r, sentence(kind, x, y, k), a, b, cut))
        for w, c in (("first", x), ("second", y)):
            a, b = store.pair(r[w])
            items.append(("alone_" + w, r, c, a, b, None))

    ck = torch.load(args.ckpt, map_location=dev)
    model = R30Editor(**ck["conf"]).to(dev).eval()
    model.load_state_dict(ck["ema"])
    from SnapMogen_model.encode_text import T5TextEncoder
    t5 = T5TextEncoder(dev, local_files_only=False, from_pretrained=ck["args"]["text_model"], model_max_length=96)
    bank = TextBank(t5, [x[2] for x in items], dev)
    del t5
    p, order, made = model.patch, sorted(range(len(items)), key=lambda k: len(items[k][4])), []
    for s in range(args.seeds):
        gen = torch.Generator(dev).manual_seed(1000 * (args.seed0 + s) + 7)
        for at in range(0, len(order), args.batch):
            idx = order[at:at + args.batch]
            rows_ = []
            for k in idx:
                raw, goal = items[k][3:5]
                n = len(goal)
                t = math.ceil(n / p) * p
                rows_.append((items[k][2], pad_to(stretch(raw, n), t), pad_to(goal, t), n, raw, np.zeros(t, np.float32), 0.0))
            cap, a, _, m, n, raw, src, _, _ = collate(rows_)
            mask = (torch.arange(a.shape[1] // p)[None] < (m // p)[:, None]).float().to(dev)
            text, a, nd, src = bank(cap), a.to(dev), n.to(dev), src.to(dev)
            shift = None
            with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"), torch.no_grad():
                if model.warp is not None:
                    pos = model.path(a, src, nd, *text, mask).float()
                    a = read_at(raw.to(dev), pos, nd)
                    if model.in_shift is not None:
                        shift = time_shift(pos, src, nd, model.patch)
                ch = model.sample(a, *text, mask, args.steps, args.cfg, gen, [1.0], shift)[0].float().cpu().numpy()
            a = a.float().cpu().numpy()
            for j, k in enumerate(idx):
                name, r, _, raw_a, goal, cut = items[k]
                even, g = stretch(raw_a, len(goal)), finish(a[j, :len(goal)], ch[j, :len(goal)], args.strength, 7)
                for w, cond, part, *rec in measured(store, r, name, cut, len(g)):
                    h = "h1" if w == "first" else "h2"
                    d = os.path.join(args.out, "rot30", h, cond, f"seed{s}")
                    os.makedirs(d, exist_ok=True)
                    np.save(os.path.join(d, r[w] + ".npy"), g[part])
                    ra, rb = (stretch(v, len(g[part])) for v in rec)
                    made.append(dict(row=r["id"], id=r[w], half=h, condition=cond, seed=s, to_a=far(g[part], even[part]), a_to_b=far(ra, rb),
                                     to_goal=far(g[part], goal[part]), a_to_goal=far(even[part], goal[part])))
    with open(os.path.join(args.out, "change.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in made)
    print(f"{len(items)} outputs, {args.seeds} seeds -> {args.out}")


if __name__ == "__main__":
    main()
