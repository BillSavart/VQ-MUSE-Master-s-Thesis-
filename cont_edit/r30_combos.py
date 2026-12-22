"""Edits made on the fly from single recordings: A and B are any two different movements that one performer recorded, both ways round, and the
instruction is put together from one sentence per movement ("do" for B, "doing" for A). Same items as EditPairs of r30.py.

rows:   {clip, who, move, mirrored}; a pair is always two clips of the same performer and both mirrored or both not
forms:  {move: [order, phrase in -ing]}
Every clip is the target of `per_clip` items; each has `choices` source movements, drawn once (their sentences are encoded before the training),
and takes one of them, and one of its recordings, at random whenever it is drawn.
"""
import math
import random
import re

import numpy as np
from torch.utils.data import Dataset

from cont_edit.r30 import pad_to, stretch

SWAP = {"left": "right", "right": "left", "clockwise": "counterclockwise", "counterclockwise": "clockwise", "leftward": "rightward", "rightward": "leftward",
        "leftwards": "rightwards", "rightwards": "leftwards"}
WORDS = re.compile(r"\b(" + "|".join(SWAP) + r")\b", re.I)


def mirror(t):
    return WORDS.sub(lambda m: SWAP[m[1].lower()].capitalize() if m[1][0].isupper() else SWAP[m[1].lower()], t)


def small(t):
    return t[0].lower() + t[1:]


SAY = (lambda do, doing: do,
       lambda do, doing: f"{do.rstrip('.')} instead of {doing}.",
       lambda do, doing: f"Instead of {doing}, {small(do)}")


class Combos(Dataset):
    def __init__(self, store, rows, forms, patch=4, per_clip=2, choices=4, frames=(30, 600), ratio=3.0, seed=0, timing=False, negatives=False):
        self.store, self.patch, self.timing, self.negatives, self.ratio, r = store, patch, timing, negatives, ratio, random.Random(seed)
        n = lambda c: store.at[c][2]  # noqa: E731
        rows = [x for x in rows if x["move"] in forms and x["clip"] in store.at and frames[0] <= n(x["clip"]) <= frames[1]]
        self.by = {}
        for x in rows:
            self.by.setdefault((x["who"], x["mirrored"]), {}).setdefault(x["move"], []).append(x["clip"])
        self.ids, self.rows = [], []  # rows: (target clip, performer, [(source movement, instruction)])
        for x in sorted(rows, key=lambda x: x["clip"]):
            who, own = (x["who"], x["mirrored"]), forms[x["move"]]
            others = sorted(m for m, cs in self.by[who].items() if m != x["move"] and forms[m][0] != own[0]
                            and any(1 / ratio <= n(c) / n(x["clip"]) <= ratio for c in cs))
            if not others:
                continue
            for k in range(per_clip):
                some = [(m, r.choice(SAY)(own[0], forms[m][1])) for m in r.sample(others, min(choices, len(others)))]
                self.rows.append((x["clip"], who, [(m, mirror(t)) if x["mirrored"] else (m, t) for m, t in some]))
                self.ids.append(f"Z{x['clip']}#{k}")

    def frames(self, k):
        return int(math.ceil(self.store.at[self.rows[k][0]][2] / self.patch) * self.patch)

    def captions(self):
        return sorted({t for _, _, some in self.rows for _, t in some})

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        clip, who, some = self.rows[k]
        b = self.store.get(clip)
        n = len(b)
        move, caption = random.choice(some)
        a = self.store.get(random.choice([c for c in self.by[who][move] if 1 / self.ratio <= self.store.at[c][2] / n <= self.ratio]))
        m = int(math.ceil(n / self.patch) * self.patch)
        item = (caption, None) if self.negatives else caption, pad_to(stretch(a, n), m), pad_to(b, m), n
        if not self.timing:
            return item
        pos = np.linspace(0, len(a) - 1, n)
        return (*item, a, np.concatenate([pos, np.full(m - n, pos[-1])]).astype(np.float32), 0.0)  # read evenly, no timing label
