"""Edits with two steps in time, made from two recorded edits: A = A1 then A2, target = B1 then B2.

No motion is generated: every half is a recorded clip, the partner is drawn among edits whose poses meet at the seam, and
the last and first BLEND frames share the small difference that is left. Three kinds of item:
    both    "First, X. Then, Y."                              target B1 + B2
    first   "In the first part, X. Keep the rest unchanged."  target B1 + A2
    second  "Keep the first part unchanged. Then, Y."         target A1 + B2
The last two are edits of a part of the time with an exact answer for the part that must stay.
"""
import math
from pathlib import Path

import numpy as np

from cont_edit.r30 import DIM, GROUPS, RATE, pad_to, stretch

BLEND = 6  # frames on either side of the seam (0.2 s)
KINDS = ("both", "first", "second")
# the first wording of each kind is the one used for validation
WORDS = {
    "both": ("First, {x}. Then, {y}.", "At the beginning, {x}. After that, {y}.", "In the first part, {x}. In the second part, {y}.",
             "{X}, and then {y}.", "Start by this change: {x}. Later in the motion, {y}."),
    "first": ("In the first part, {x}. Keep the rest unchanged.", "At the beginning, {x}. Leave everything after that as it is.",
              "{X}, but only in the first part of the motion.", "Change only the start: {x}."),
    "second": ("Keep the first part unchanged. Then, {y}.", "Leave the beginning as it is. After that, {y}.",
               "{Y}, but only in the second part of the motion.", "Change only the end: {y}."),
}
NEW_WORDS = {  # never used in training: is it the meaning or the wording?
    "both": "Do this as the opening step: {x}. When it is over, {y}.", "first": "Only the opening is different: {x}.",
    "second": "Only the closing stretch is different: {y}.",
}
SMOOTH = np.zeros(DIM, bool)  # what the seam blends: the pose, not the steps per frame and the contacts
for _g in ("root_y", "tilt", "rot", "pos"):
    SMOOTH[GROUPS[_g]] = True


def sentence(kind, x, y, k=0):
    """one instruction out of two; k None: the wording kept for tests"""
    low = lambda s: s[:1].lower() + s[1:]  # noqa: E731
    up = lambda s: s[:1].upper() + s[1:]  # noqa: E731
    x, y = x.strip().rstrip(". "), y.strip().rstrip(". ")
    return (NEW_WORDS[kind] if k is None else WORDS[kind][k % len(WORDS[kind])]).format(x=low(x), y=low(y), X=up(x), Y=up(y))


def seam(x, y, blend=BLEND):
    """x then y (T, 269); the poses on both sides of the seam move half of the jump each, fading out over `blend` frames"""
    x, y = x.copy(), y.copy()
    jump = (y[0] - x[-1]) * SMOOTH
    k = min(blend, len(x), len(y))
    w = (np.arange(1, k + 1) / k / 2)[:, None].astype(np.float32)
    x[-k:] += w * jump
    y[:k] -= w[::-1] * jump
    return np.concatenate([x, y])


def gap(p, q):
    """largest of the mean joint distance and the height difference, cm; p, q (..., 64) = root height and 21 joints"""
    d = p - q
    joints = np.linalg.norm(d[..., 1:].reshape(*d.shape[:-1], 21, 3), axis=-1).mean(-1)
    return 100 * np.maximum(joints, np.abs(d[..., 0]))


class Ends:
    """first and last pose of clips"""

    def __init__(self, store):
        self.store, self.at = store, {}

    def __call__(self, clip):
        if clip not in self.at:
            part, s, n = self.store.at[clip]
            x = self.store.x[part][[s, s + n - 1]].astype(np.float32) * self.store.unit
            self.at[clip] = np.concatenate([x[:, GROUPS["root_y"]], x[:, GROUPS["pos"]]], 1)
        return self.at[clip]


def choose(store, ids, count, seed=0, max_gap=4.0, max_frames=600, min_frames=30, uneven=0.1, tries=400, same=None,
           every=False):
    """`count` items {id, kind, first, second}: the three kinds in turn. A partner is drawn among `tries` random edits whose
    poses meet at the seam in A and in the target (max_gap, cm) and that share no clip with the edit.
    uneven: A and B of a half may differ in length by this share (A is read uniformly at the target's length, so a half that
    stays would otherwise have to be re-timed). same: id -> group; partners come from another group.
    every: rows (kind "both") that fit all three kinds, and no edit is used twice (tests)."""
    rng, ends = np.random.default_rng(seed), Ends(store)
    f = {i: store.frames(i) for i in ids}
    ids = [i for i in ids if min(f[i]) >= min_frames and abs(f[i][0] - f[i][1]) <= uneven * f[i][1]]
    a = np.array([ends(store.pairs[i][0]) for i in ids])  # (N, 2 ends, 64)
    b = np.array([ends(store.pairs[i][1]) for i in ids])
    n = np.array([max(f[i]) for i in ids])
    out, miss, used = [], 0, np.zeros(len(ids), bool)
    while len(out) < count and miss < 20 * count:
        kind, k = "both" if every else KINDS[len(out) % 3], int(rng.integers(len(ids)))
        if used[k]:
            miss += 1
            continue
        js = rng.integers(len(ids), size=tries)
        ta, tb = (b if kind != "second" else a), (b if kind != "first" else a)
        ok = (gap(a[k, 1], a[js, 0]) < max_gap) & (gap(ta[k, 1], tb[js, 0]) < max_gap) & (n[k] + n[js] <= max_frames) & ~used[js] & (js != k)
        if every:
            ok &= (gap(b[k, 1], a[js, 0]) < max_gap) & (gap(a[k, 1], b[js, 0]) < max_gap)
        mine = set(store.pairs[ids[k]])
        js = [j for j in js[ok] if mine.isdisjoint(store.pairs[ids[j]]) and (same is None or same.get(ids[j], ids[j]) != same.get(ids[k], ids[k]))]
        if not js:
            miss += 1
            continue
        out.append(dict(id=f"J{seed}_{len(out):06d}", kind=kind, first=ids[k], second=ids[js[0]]))
        if every:
            used[[k, js[0]]] = True
    return out


CUT = 60  # frames of one edit in a short joined edit (2 s)


def choose_short(store, ids, seed=0, max_gap=8.0, step=5, uneven=0.1):
    """Joined edits of CUT + CUT frames, as long as one MotionFix clip: published editors place the target after the longest A of the
    batch, so they cannot read more frames than in their training. Of each edit only a window in which the change is at least the edit's
    own mean change; the poses meet at the seam in A, in the target and in both mixtures (max_gap, cm). No edit is used twice.
    -> rows {id, kind, first, second, cut: {first, second: start of the window in B's frames}}"""
    rng, wins = np.random.default_rng(seed), {}
    for i in ids:
        a, b = store.pair(i)
        n = len(b)
        if n < CUT or abs(len(a) - n) > uneven * n:
            continue
        p, q = (np.concatenate([v[:, GROUPS["root_y"]], v[:, GROUPS["pos"]]], 1) for v in (stretch(a, n), b))
        d = np.linalg.norm((p - q)[:, 1:].reshape(n, 21, 3), axis=-1).mean(-1)
        s = np.array([x for x in range(0, n - CUT + 1, step) if d[x:x + CUT].mean() >= d.mean()], int)
        if len(s):
            wins[i] = s, p[s], q[s], p[s + CUT - 1], q[s + CUT - 1]
    free, out = list(wins), []
    for k in rng.permutation(len(free)):
        i = free[k]
        if i not in wins:
            continue
        s, _, _, pe, qe = wins.pop(i)
        mine, found = set(store.pairs[i]), []
        for j, (t, ps, qs, _, _) in wins.items():
            if mine.isdisjoint(store.pairs[j]):
                worst = np.max([gap(x[:, None], y[None]) for x in (pe, qe) for y in (ps, qs)], 0)
                found += [(j, int(s[u]), int(t[v])) for u, v in np.argwhere(worst < max_gap)]
        if found:
            j, u, v = found[int(rng.integers(len(found)))]
            del wins[j]
            out.append(dict(id=f"C{seed}_{len(out):06d}", kind="both", first=i, second=j, cut=dict(first=u, second=v)))
    return out


def part(store, row, w):
    """recorded A and B of one half; with row["cut"] only its window, A read at B's length first"""
    a, b = store.pair(row[w])
    if "cut" not in row:
        return a, b
    s = row["cut"][w]
    return stretch(a, len(b))[s:s + CUT], b[s:s + CUT]


def measured(store, row, name, cut, n):
    """what is measured of an output of n frames -> [(half, condition, frames, A, B of the recorded edit)]; cut None: one edit alone"""
    if cut is not None:
        return [(w, name, s, *part(store, row, w)) for w, s in (("first", slice(0, cut)), ("second", slice(cut, n)))]
    w = name[6:]
    whole = [(w, "alone", slice(0, n), *store.pair(row[w]))]
    if "cut" not in row:
        return whole
    s = row["cut"][w]
    return whole + [(w, "alone_window", slice(s, s + CUT), *part(store, row, w))]


def build(store, row):
    """-> A (Ta, 269) on its own timeline, target (T, 269), the target's seam"""
    (a1, b1), (a2, b2) = part(store, row, "first"), part(store, row, "second")
    t1, t2 = (b1 if row["kind"] != "second" else a1), (b2 if row["kind"] != "first" else a2)
    return seam(a1, a2), seam(t1, t2), len(t1)


def label(folders, i, frames_a, n):
    """where the DTW match reads A (30 fps frames) for each of n frames of B, or None (as in r30.EditPairs)"""
    for folder, scale in folders:
        f = Path(folder) / f"{i}.npy"
        if f.exists():
            w = np.load(f) * scale
            return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(w)), w).clip(0, frames_a - 1)
    return None


class Joined:
    """joined edits with the same items as r30.EditPairs. Timing labels: each half's own match, one
    after the other; a half that stays is read at its own speed, which is exact."""

    def __init__(self, store, rows, texts, patch=4, wordings=True, timing=None, negatives=False, say=None):
        """texts: id -> list of sentences of the recorded edits; one fixed sentence per item, so that all of them can be
        encoded beforehand. wordings False: always the first wording of the kind and the first sentences (validation)
        say: (kind, x, y, number of the item) -> instruction, in place of the wordings above (r30_words.Wide)
        negatives: the caption becomes (caption, None), no wrong instruction of its own, as in r30.Described"""
        self.negatives = negatives
        self.store, self.patch, self.rows, self.timing = store, patch, rows, timing
        self.ids = [r["id"] for r in rows]
        self.text = {}
        for q, r in enumerate(rows):
            rng = np.random.default_rng(q)
            x, y = (texts[r[w]][int(rng.integers(len(texts[r[w]]))) if wordings else 0] for w in ("first", "second"))
            k = int(rng.integers(60)) if wordings else 0
            self.text[r["id"]] = say(r["kind"], x, y, q) if say and wordings else sentence(r["kind"], x, y, k)
        f = [(store.frames(r["first"]), store.frames(r["second"])) for r in rows]
        self.n = [x[r["kind"] != "second"] + y[r["kind"] != "first"] for r, (x, y) in zip(rows, f)]

    def frames(self, k):
        return int(math.ceil(self.n[k] / self.patch) * self.patch)

    def captions(self):
        return sorted(set(self.text.values()))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        r = self.rows[k]
        a, b, cut = build(self.store, r)
        n, m = len(b), self.frames(k)
        caption = self.text[self.ids[k]]
        item = (caption, None) if self.negatives else caption, pad_to(stretch(a, n), m), pad_to(b, m), n
        if self.timing is None:
            return item
        pos, has, at = np.linspace(0, len(a) - 1, n), 0.0, 0
        halves = []
        for w, other, t in (("first", "second", cut), ("second", "first", n - cut)):
            own = self.store.frames(r[w])[0]
            halves.append(np.arange(t, dtype=float) if r["kind"] == other else label(self.timing, r[w], own, t))
            if halves[-1] is not None:
                halves[-1] = halves[-1] + at
            at += own
        if all(h is not None for h in halves):
            pos, has = np.maximum.accumulate(np.concatenate(halves)), 1.0
        return (*item, a, np.concatenate([pos, np.full(m - n, pos[-1])]).astype(np.float32), has)


assert RATE[0] and not SMOOTH[RATE].any()
