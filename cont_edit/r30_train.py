"""Train the rot30 editor (cont_edit/r30.py).

    python cont_edit/r30_train.py --store <dir> --texts <dir> --train <ids> --val name=<ids> [--val name=<ids>] --out <dir>

--repeat <first characters>=<n> draws the ids that start with them n times per epoch (e.g. a small data set in a mix).
--groups <json lines {id, group}> --group-cap <n>: every epoch draws at most n random items of a group (e.g. the takes of
one pair), so that a few large groups do not lead the training; all items stay in use over the epochs.
Checkpoints: best.tar (EMA, lowest mean of the val losses), latest.tar (to resume; removed by --clean at the end).
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from cont_edit.r30 import Both, Described, EditPairs, R30Editor, Store, TextBank, collate, read_at, time_shift  # noqa: E402
from cont_edit.r30_combos import Combos  # noqa: E402
from cont_edit.r30_join import Joined, choose  # noqa: E402
from cont_edit.r30_words import Wide  # noqa: E402
from SnapMogen_model.encode_text import T5TextEncoder  # noqa: E402


class Batches:
    """items of similar length, at most max_items and max_tokens padded tokens, new grouping every epoch
    turns: a batch holds (item, how often the item was drawn before) instead of the item, see EditPairs.wording"""

    def __init__(self, frames, patch, max_items, max_tokens, repeat=None, shuffle=True, seed=0, groups=None, cap=0, turns=False):
        self.tok = np.asarray(frames) // patch
        self.rep = np.broadcast_to(np.asarray(1 if repeat is None else repeat), len(frames))
        self.idx = np.repeat(np.arange(len(frames)), self.rep)
        self.copy = np.concatenate([np.arange(n) for n in self.rep]) if turns else None  # which of an item's copies within one epoch
        self.epoch = 0
        self.max_items, self.max_tokens, self.shuffle, self.rng = max_items, max_tokens, shuffle, random.Random(seed)
        self.members = None
        if cap and groups is not None:
            by = {}
            for k, i in enumerate(self.idx):
                by.setdefault(groups[i], []).append(k)
            self.members, self.cap = [np.asarray(v) for v in by.values()], cap
        self.n = len(self._make(False))

    def _make(self, shuffle, epoch=None):
        pos, r = np.arange(len(self.idx)), np.random.RandomState(self.rng.randrange(2 ** 31) if shuffle else 0)
        if self.members is not None:
            pos = pos[np.concatenate([v if len(v) <= self.cap else r.choice(v, self.cap, replace=False) for v in self.members])]
        if shuffle:
            r.shuffle(pos)
        out, chunk = [], self.max_items * 100 if self.shuffle else len(pos)
        for s in range(0, len(pos), chunk):
            part = pos[s:s + chunk]
            cur, longest = [], 0
            for p in part[np.argsort(self.tok[self.idx[part]], kind="stable")]:
                i = self.idx[p]
                longest = max(longest, self.tok[i])
                if cur and (len(cur) >= self.max_items or longest * (len(cur) + 1) > self.max_tokens):
                    out.append(cur)
                    cur, longest = [], self.tok[i]
                cur.append(int(i) if epoch is None else (int(i), int(epoch * self.rep[i] + self.copy[p])))
            out.append(cur)
        if shuffle:
            self.rng.shuffle(out)
        return out

    def __iter__(self):
        return iter(self._make(self.shuffle)) if self.copy is None else self._turns()

    def _turns(self):
        """counts a round when its first batch is asked for: a DataLoader with workers calls iter() twice before its first round"""
        self.epoch += 1
        yield from self._make(self.shuffle, self.epoch - 1)

    def __len__(self):
        return self.n


def read_ids(path):
    return [x.strip() for x in open(path) if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--parts", default="bones,motionfix")
    ap.add_argument("--texts", required=True)
    ap.add_argument("--more-texts", help="folder with the instructions of training ids that --texts does not have")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", help="start from the EMA weights and data statistics of this checkpoint (fine-tuning)")
    ap.add_argument("--described", help="json lines {clip, captions}: also train on single clips with their descriptions "
                    "(r30.Described); 500 of them are kept for validation")
    ap.add_argument("--other-a", type=float, default=0.3, help="share of these draws whose A is some other clip")
    ap.add_argument("--joined", type=int, default=0, help="this many edits with two steps in time, each made of two training edits "
                    "(r30_join.py); one in six from MotionFix if --train has it. Needs a longer --text-len")
    ap.add_argument("--joined-wide", action="store_true", help="their instructions in several hundred wordings (r30_words.py), not in four or five")
    ap.add_argument("--combos", help="folder with clips.jsonl and forms.json: also train on any two movements that one performer recorded (r30_combos.py)")
    ap.add_argument("--combos-near", help="json {movement: [movements close enough to it]}: only those are paired (r30_combos.py near)")
    ap.add_argument("--combos-people", action="store_true", help="the combinations' instructions take the forms of MotionFix's sentences, as often as there")
    ap.add_argument("--combos-per-clip", type=int, default=2, help="items per epoch with the same target recording")
    ap.add_argument("--stats", help="take the data statistics (mean, scales, change directions) of this checkpoint")
    ap.add_argument("--ae", help="checkpoint of ae30_train.py: edit in its latent space (--patch must be its stride)")
    ap.add_argument("--ae-plain", action="store_true", help="the output is the decoded motion, not A + a difference of two")
    ap.add_argument("--place", type=float, default=0.0, help="weight of three more channels: where B is relative to A (0 = none)")
    ap.add_argument("--rhythm", type=float, default=0.0, help="weight of three more channels: how fast B moves relative to A (0 = none)")
    ap.add_argument("--local-layers", type=int, default=0, help="the first n layers read only the nearest 3, 5, 7, ... tokens")
    ap.add_argument("--shift", action="store_true", help="tell the network how reading A along the timing path moved it in time (needs --warp-head)")
    ap.add_argument("--whole", action="store_true", help="ablation: make B's latent itself, not its difference from A's (needs --ae and --ae-plain)")
    ap.add_argument("--qk-norm", action="store_true", help="queries and keys of the self attention at unit size: scores cannot grow without a limit")
    ap.add_argument("--repeat", action="append", default=[])
    ap.add_argument("--groups", help="json lines {id, group}; ids without one are their own group")
    ap.add_argument("--group-cap", type=int, default=0, help="at most this many items of a group per epoch (0 = all)")
    ap.add_argument("--warp-head", type=int, default=0, help="layers of the timing head (0 = none)")
    ap.add_argument("--warp-dir", action="append", default=[], help="<folder>=<30 fps frames per label frame>")
    ap.add_argument("--warp-weight", type=float, default=1.0)
    ap.add_argument("--velocity-loss", action="store_true", help="plain velocity error instead of the unit-variance target's")
    ap.add_argument("--own-warp", type=float, default=0.5, help="share of items whose A is read along the EMA head's own path")
    ap.add_argument("--pair", type=float, default=0.0, help="weight of the pair loss against wrong instructions (0 = off)")
    ap.add_argument("--teacher", help="checkpoint of a trained editor (same --ae): on every item also stay close to its answer to the first line of the "
                    "item's file, whatever line this network reads; its data statistics are taken too")
    ap.add_argument("--teacher-weight", type=float, default=1.0)
    ap.add_argument("--pair-frac", type=float, default=1 / 3, help="at most this share of a batch gets a wrong instruction")
    ap.add_argument("--pair-inbatch", action="store_true", help="items without another edit of the same A take another item's "
                    "instruction; items with one are picked first")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--epoch-steps", type=int, default=0, help="steps between validations (0 = a pass over the data)")
    ap.add_argument("--max-items", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=4608)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--patch", type=int, default=4)
    ap.add_argument("--dims", type=int, default=256)
    ap.add_argument("--dir-power", type=float, default=0.5, help="loss weight of a direction: (its std)^(2 power)")
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--ff", type=int, default=2048)
    ap.add_argument("--test-texts", help="the model needs its instructions in this form: validation here and r30_sample.py read them "
                    "from this folder (kept in the checkpoint)")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--speed-aug", type=float, default=0.0, help="A and B together up to (1 + this) times slower or faster")
    ap.add_argument("--word-drop", type=float, default=0.0, help="share of an instruction's words hidden in training")
    ap.add_argument("--keep-prob", type=float, default=0.05)
    ap.add_argument("--text-len", type=int, default=48)
    ap.add_argument("--turns", action="store_true", help="an item takes its wordings in turn, every one once before the first comes again, in a new "
                    "order each round (default: one drawn at random each time)")
    ap.add_argument("--text-model", default="google/flan-t5-large")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--jump", type=float, default=1.25, help="the training broke if the training or validation loss is this many times that of the "
                    "check before, or by --drift or --grow below: back two checks, at most twice, then stop without last.tar (no effect on a training that never breaks)")
    ap.add_argument("--drift", type=float, default=1.10, help="also broken if the training loss is this many times its lowest so far (43 trainings: at most "
                    "1.06 in the healthy ones; the validation loss is no use here, it may rise by overfitting)")
    ap.add_argument("--grow", type=float, default=2.0, help="also broken if the first block's qkv weight is this many times as large as the second block's "
                    "(healthy trainings: at most 1.3; broken ones 5.8 and 7)")
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    if args.teacher and (args.pair or args.described or args.joined or args.combos or args.init or args.velocity_loss):
        raise SystemExit("--teacher works with plain edits only")
    if args.turns and (args.described or args.joined or args.combos):
        raise SystemExit("--turns works with plain edits only")
    os.makedirs(args.out, exist_ok=True)

    store = Store(args.store, args.parts.split(","))
    timing = [(w.rsplit("=", 1)[0], float(w.rsplit("=", 1)[1])) for w in args.warp_dir] if args.warp_head else None
    train = EditPairs(store, read_ids(args.train), [args.texts, args.more_texts] if args.more_texts else args.texts, args.patch, args.keep_prob, timing=timing,
                      negatives=args.pair > 0, speed=args.speed_aug, first=bool(args.teacher), seed=args.seed)
    vals = {v.split("=")[0]: EditPairs(store, read_ids(v.split("=", 1)[1]), args.test_texts or args.texts, args.patch,
                                       timing=None if timing is None else []) for v in args.val}
    for v in vals.values():
        v.text = {i: t[:1] for i, t in v.text.items()}  # one fixed wording, so that the val loss is comparable
    if args.described:
        with open(args.described, encoding="utf-8") as f:
            rows = [json.loads(x) for x in f]
        random.Random(1).shuffle(rows)
        more = Described(store, rows[500:], args.patch, args.other_a, timing=bool(args.warp_head),
                         negatives=args.pair > 0)
        vals["described"] = Described(store, rows[:500], args.patch, captions=1, rest=more.rest,
                                      timing=bool(args.warp_head))
        train = Both([train, more])
    if args.joined:
        pairs_of = {"train": train.parts[0] if isinstance(train, Both) else train, "val": vals[args.val[-1].split("=")[0]]}
        rows, r0 = [], random.Random(2)
        by = {}
        for i in pairs_of["train"].ids:
            by.setdefault(store.at[store.pairs[i][0]][0], []).append(i)
        for part, share in (("bones", 5 / 6), ("motionfix", 1 / 6)) if len(by) == 2 else ((next(iter(by)), 1.0),):
            some = r0.sample(by[part], min(40000, len(by[part])))  # only their first and last poses are read
            got = choose(store, some, round(args.joined * share), seed=3 + (part == "motionfix"), uneven=0.3)
            rows += got
            print(f"joined edits from {part}: {len(got)}", flush=True)
        train = Both([*(train.parts if isinstance(train, Both) else [train]), Joined(store, rows, pairs_of["train"].text, args.patch, timing=timing,
                                                                                                  negatives=args.pair > 0, say=Wide() if args.joined_wide else None)])
        some = choose(store, pairs_of["val"].ids, 300, seed=5, uneven=0.3)
        if some:
            vals["joined"] = Joined(store, some, pairs_of["val"].text, args.patch, wordings=False, timing=None if timing is None else [])
    if args.combos:
        with open(os.path.join(args.combos, "clips.jsonl")) as f:
            rows = [json.loads(x) for x in f]
        with open(os.path.join(args.combos, "forms.json"), encoding="utf-8") as f:
            forms = json.load(f)
        held = {c for v in vals.values() if hasattr(v.store, "pairs") for i in v.ids if i in v.store.pairs for c in v.store.pairs[i]}
        assert not held & {x["clip"] for x in rows}, "a validation clip among the combinations"
        near = None
        if args.combos_near:
            with open(args.combos_near) as f:
                near = {m: set(v) for m, v in json.load(f).items()}
        more = Combos(store, rows, forms, args.patch, args.combos_per_clip, seed=4, timing=bool(args.warp_head), negatives=args.pair > 0, near=near,
                      people=args.combos_people)
        print(f"combinations: {len(more)} items per epoch, {len({(k, m) for k, (_, _, s) in enumerate(more.rows) for m, _ in s})} item and source "
              f"movement choices, {len(more.captions())} instructions", flush=True)
        train = Both([*(train.parts if isinstance(train, Both) else [train]), more])
    rep = np.ones(len(train), int)
    for r in args.repeat:
        head, n = r.split("=")
        rep[[i.lstrip("M").startswith(head) for i in train.ids]] = int(n)
    groups = None
    if args.groups:
        with open(args.groups) as f:
            of = {r["id"]: r["group"] for r in map(json.loads, f)}
        groups = [of.get(i, i) for i in train.ids]
    batches = Batches([train.frames(k) for k in range(len(train))], args.patch, args.max_items, args.max_tokens, rep,
                      seed=args.seed, groups=groups, cap=args.group_cap, turns=args.turns)
    drawn = sum(len(b) for b in batches._make(False))
    print(f"training pairs {len(train)} ({drawn} per epoch, {len(batches)} steps), val "
          + ", ".join(f"{k} {len(v)}" for k, v in vals.items()), flush=True)
    kw = dict(collate_fn=collate, num_workers=args.workers, pin_memory=dev.type == "cuda")
    loader = DataLoader(train, batch_sampler=batches, persistent_workers=args.workers > 0, **kw)
    vloaders = {k: DataLoader(v, batch_sampler=Batches([v.frames(i) for i in range(len(v))], args.patch, args.max_items,
                                                       args.max_tokens, shuffle=False), **kw) for k, v in vals.items()}

    t5 = T5TextEncoder(dev, local_files_only=False, from_pretrained=args.text_model, model_max_length=args.text_len)
    bank = TextBank(t5, [c for d in [train, *vals.values()] for c in d.captions()], dev)
    text_dim = next(iter(bank.at.values())).shape[1]
    del t5
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"{len(bank.at)} captions encoded", flush=True)

    conf = dict(patch=args.patch, dims=args.dims, d_model=args.d_model, layers=args.layers, dropout=args.dropout,
                dir_power=args.dir_power, text_dim=text_dim, ff=args.ff)
    if args.place:
        conf["place"] = args.place
    if args.rhythm:
        conf["rhythm"] = args.rhythm
    if args.local_layers:
        conf["local_layers"] = args.local_layers
    if args.whole:
        conf["whole"] = True
    if args.qk_norm:
        conf["qk_norm"] = True
    if args.warp_head:
        conf["warp_layers"] = args.warp_head
    if args.shift:
        conf["shift"] = True
    if args.ae:
        ae = torch.load(args.ae, map_location=dev)
        conf.update(ae=ae["conf"], ae_plain=args.ae_plain)
    model = R30Editor(**conf).to(dev)
    if args.ae:
        model.ae.load_state_dict(ae["ema"])
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01)
    step, best, latest = 0, float("inf"), os.path.join(args.out, "latest.tar")
    older = os.path.join(args.out, "older.tar")  # the check before the latest one
    before, rolled = (float("inf"), float("inf")), 0  # training and validation loss at the last good check; times gone back
    lowest = float("inf")  # training loss
    if os.path.exists(latest):
        ck = torch.load(latest, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        ema = copy.deepcopy(model)
        ema.load_state_dict(ck["ema"])
        step, best = ck["step"], ck["best"]
        before, rolled = ck.get("before", before), ck.get("rolled", 0)
        lowest = ck.get("lowest", before[0])
        print(f"resumed at step {step}", flush=True)
    else:
        if args.init:
            lost = model.load_state_dict(torch.load(args.init, map_location=dev)["ema"], strict=False)
            if lost.unexpected_keys or any(not k.startswith(("warp.", "in_shift")) for k in lost.missing_keys):  # a new timing head is fine
                raise SystemExit(f"--init does not fit: {lost}")
        elif args.stats or args.teacher:
            have = torch.load(args.teacher or args.stats, map_location=dev)["ema"]
            model.load_state_dict({k: have[k] if k in ("mean", "std", "basis", "dir_std", "place_std", "rhythm_std") or k.startswith("ae.") else v
                                   for k, v in model.state_dict().items()})
        else:
            few = []
            for x in loader:
                few.append((x[1] if len(x) == 5 else read_at(x[5], x[7], x[4]), x[2], x[4]))
                if len(few) >= min(60, len(batches)):
                    break
            kept = model.fit(few)
            print(f"{args.dims} directions keep {100 * kept:.2f} % of the change's energy", flush=True)
        ema = copy.deepcopy(model)
    teacher = None
    if args.teacher:
        ck = torch.load(args.teacher, map_location=dev)
        teacher = R30Editor(**ck["conf"]).to(dev)
        teacher.load_state_dict(ck["ema"])
        teacher.eval().requires_grad_(False)
        same = teacher.state_dict()
        off = [k for k, v in model.state_dict().items() if (k in ("mean", "std", "basis", "dir_std", "place_std", "rhythm_std") or k.startswith("ae."))
               and not torch.equal(v, same[k])]
        if off or teacher.dims != model.dims or teacher.patch != model.patch:
            raise SystemExit(f"the teacher answers in other units: {off}")
        print(f"teacher at step {ck['step']}, weight {args.teacher_weight}", flush=True)
        del ck, same
    model.velocity_loss, model.word_drop = args.velocity_loss, args.word_drop
    ema.requires_grad_(False)
    print(f"parameters {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M", flush=True)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        return args.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, (s - args.warmup) / max(1, args.steps - args.warmup)))))

    def hold():
        """The loop that runs away stays as it is from here on. 12-19: when a training broke, the time-step embedding and the first block's scales drove
        each other up; holding the embedding alone looked enough over 3,000 steps. 12-23: it is not. Two more trainings then drifted for 15,000 to 20,000
        steps: the first block's qkv and scale weights reached 5 to 7 times their usual size (attention scores without a limit), the input layers' biases
        3 to 4 times. So all of that loop is held: embedding, input layers, the first block's scales and qkv."""
        for k, p in model.named_parameters():
            if k.startswith(("t_mlp.", "in_x.", "in_a.", "in_da.", "in_shift", "blocks.0.ada.", "blocks.0.qkv.")):
                p.requires_grad_(False)
                p.grad = None

    def grown():
        """size of the first block's qkv weight against the second block's"""
        return float(model.blocks[0].qkv.weight.norm() / model.blocks[1].qkv.weight.norm()) if len(model.blocks) > 1 else 1.0
    if rolled:
        hold()

    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")

    def wrong(cap, neg):
        """(rows, tok, tmask) of at most pair_frac of the batch; None if there is no candidate"""
        sel = [k for k, c in enumerate(neg) if c]
        random.shuffle(sel)
        if args.pair_inbatch:
            rest = [k for k, c in enumerate(neg) if c is None]
            sel += random.sample(rest, len(rest))
        out, words = [], []
        for k in sel[:max(1, round(args.pair_frac * len(cap)))]:
            c = neg[k]
            if c is None:
                others = [x for x in cap if x != cap[k]]
                if not others:
                    continue
                c = random.choice(others)
            out.append(k)
            words.append(c)
        return (torch.tensor(out, device=dev), *bank(words)) if out else None

    pairs = [0.0, 0]

    def run(net, x, own=1.0):
        """own: share of the items read along the EMA timing head's path, as at test time (the others along the match)"""
        cap, a, b, m, n = x[:5]
        neg = teach = None
        if args.teacher and isinstance(cap[0], tuple):
            cap, told = [c[0] for c in cap], [c[1] for c in cap]
            teach = teacher, *bank(told)
        elif isinstance(cap[0], tuple):
            cap, other = [c[0] for c in cap], [c[1] for c in cap]
            neg = wrong(cap, other)

        def total(a, shift=None):
            res = net.loss(a, b, *text, mask, neg=neg, shift=shift, teach=teach)
            if teach is not None:
                pairs[0], pairs[1] = pairs[0] + float(res[1]), pairs[1] + 1
                return res[0] + args.teacher_weight * res[1]
            if neg is None:
                return res
            pairs[0], pairs[1] = pairs[0] + float(res[1]), pairs[1] + 1
            return res[0] + args.pair * res[1]
        a, b = a.to(dev, non_blocking=True), b.to(dev, non_blocking=True)
        mask = (torch.arange(a.shape[1] // args.patch, device=dev)[None] < (m.to(dev) // args.patch)[:, None]).float()
        text = bank(cap)
        if net.warp is None:
            with torch.autocast(**amp):
                return total(a)
        raw, src, true, has = (y.to(dev, non_blocking=True) for y in x[5:])
        n = n.to(dev)
        with torch.autocast(**amp):
            wl = net.path_loss(net.path(a, src, n, *text, mask), true, has, src, n)
            with torch.no_grad():
                mine = ema.path(a, src, n, *text, mask)
                take = torch.rand(len(a), device=dev) < own
                at = torch.where(take[:, None], mine, true)
                read = read_at(raw, at, n)
                shift = time_shift(at, src, n, args.patch) if net.in_shift is not None else None
            return total(read, shift) + args.warp_weight * wl

    every = args.epoch_steps or len(batches)
    t0, acc, n, steep = time.time(), 0.0, 0, 0.0
    model.train()
    batches.epoch = step // len(batches)  # the turns start with round 0; after a restart they go on about where they were
    while step < args.steps:
        for x in loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            loss = run(model, x, args.own_warp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for p, q in zip(ema.parameters(), model.parameters()):
                    p.lerp_(q, 1 - args.ema)
            step, acc, n, steep = step + 1, acc + float(loss), n + 1, max(steep, float(norm))
            if step % every == 0 or step >= args.steps:
                state = torch.get_rng_state(), torch.cuda.get_rng_state_all() if dev.type == "cuda" else None
                ema.eval()
                res = {}
                with torch.no_grad():
                    for k, v in vloaders.items():
                        torch.manual_seed(1234)
                        ls = [(float(run(ema, y)), len(y[0])) for y in v for _ in range(2)]
                        res[k] = sum(a * b for a, b in ls) / sum(b for _, b in ls)
                torch.set_rng_state(state[0])
                if state[1] is not None:
                    torch.cuda.set_rng_state_all(state[1])
                score = float(np.mean(list(res.values())))
                tag = " (best)" if score < best else ""
                print(f"step {step}/{args.steps}: train {acc / n:.4f}, val " + ", ".join(f"{k} {v:.4f}" for k, v in res.items())
                      + (f", pair {pairs[0] / pairs[1]:.4f}" if pairs[1] else "") + f"{tag}, lr {lr_at(step):.1e}, {n / (time.time() - t0):.1f} it/s", flush=True)
                size = grown()
                if not (acc / n < args.jump * before[0] and score < args.jump * before[1] and acc / n < args.drift * lowest and size < args.grow):  # also true for nan
                    # 12-19: r30u_s1 went from 0.36 to 1.20 in its last 6,000 steps and was saved as if nothing had happened
                    print(f"broken at step {step}: training loss {before[0]:.4f} -> {acc / n:.4f}, val {before[1]:.4f} -> {score:.4f}, "
                          f"largest gradient {steep:.3g}, lowest training loss {lowest:.4f}, first qkv {size:.2f} times the second", flush=True)
                    rolled += 1
                    if rolled > 2 or not os.path.exists(latest):
                        raise SystemExit("training broke and was stopped; no last.tar")
                    ck = torch.load(older if os.path.exists(older) else latest, map_location=dev)
                    model.load_state_dict(ck["model"])
                    opt.load_state_dict(ck["optim"])
                    ema.load_state_dict(ck["ema"])
                    step, before = ck["step"], ck.get("before", before)
                    lowest = ck.get("lowest", before[0])
                    ck["rolled"] = rolled  # counted also after a restart
                    torch.save(ck, latest + ".tmp")
                    os.replace(latest + ".tmp", latest)
                    del ck
                    torch.manual_seed(args.seed + 1000 * rolled)  # not the same noise again
                    hold()
                    print(f"back to step {step} ({rolled} of 2)", flush=True)
                    t0, acc, n, steep, pairs[:] = time.time(), 0.0, 0, 0.0, [0.0, 0]
                    model.train()
                    continue
                before, lowest = (acc / n, score), min(lowest, acc / n)
                meta = dict(conf=conf, args=vars(args), step=step, val=res, rolled=rolled)
                if score < best:
                    best = score
                    torch.save(dict(ema=ema.state_dict(), **meta), os.path.join(args.out, "best.tar"))
                torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), optim=opt.state_dict(), best=best, before=before, lowest=lowest, **meta),
                           latest + ".tmp")
                if os.path.exists(latest):
                    os.replace(latest, older)
                os.replace(latest + ".tmp", latest)
                t0, acc, n, steep, pairs[:] = time.time(), 0.0, 0, 0.0, [0.0, 0]
                model.train()
            if step >= args.steps:
                break
    torch.save(dict(ema=ema.state_dict(), conf=conf, args=vars(args), step=step, rolled=rolled), os.path.join(args.out, "last.tar"))
    if args.clean:
        for f in (latest, older):
            if os.path.exists(f):
                os.remove(f)
    print("training done", flush=True)


if __name__ == "__main__":
    main()
