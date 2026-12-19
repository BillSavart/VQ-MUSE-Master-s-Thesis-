"""Many ways to say which part of the time an edit is for (r30_join.py makes the motions).

r30i learned joined edits from four or five wordings per kind. With those wordings it edits one part only, with a wording it
has not seen it changes the other part too. Here a training item draws its wording from several hundred, put together from
time expressions and from ways to say "leave the rest".

HELD_OUT is for tests only. Every sentence of it rests on an expression that no training sentence contains (KEPT_OUT, checked
on import), so a model cannot pass by knowing the words. Both lists were written by the same person; that is a limit to state.

    python cont_edit/r30_words.py        how many there are, and a made-up example of each kind
"""
import itertools
import re

import numpy as np

EARLY = ("in the first part", "at the beginning", "at the start", "in the first half", "during the first half", "early on", "in the early part",
         "in the first section", "right at the beginning", "before the middle", "while the motion starts", "in the initial phase")
LATE = ("in the second part", "at the end", "towards the end", "in the second half", "during the second half", "later on", "in the later part",
        "in the last section", "right at the end", "after the middle", "while the motion finishes", "in the final phase")
KEEP_LATE = ("keep the rest unchanged", "leave everything after that as it is", "the rest stays the same", "the second half stays as it was",
             "do not change the later part", "after that, follow the original", "then go on as in the original", "the end is not edited",
             "from the middle on, nothing changes", "keep the original motion afterwards")
KEEP_EARLY = ("keep the first part unchanged", "leave the beginning as it is", "the start stays the same", "the first half stays as it was",
              "do not change the early part", "up to the middle, follow the original", "begin as in the original", "the beginning is not edited",
              "until the middle, nothing changes", "keep the original motion at first")
# {e} {E}: the edit; {t} {T}: when; {k} {K}: what stays
ONE = ("{T}, {e}. {K}.", "{E} {t}. {K}.", "{E} {t}, and {k}.", "{K}. {T}, {e}.", "{K}, but {t}, {e}.", "{E}, but only {t}.", "Only {t}, {e}.",
       "{T} only, {e}.", "Change the motion only {t}: {e}.", "This edit is only for the part {p}: {e}.", "{E}. This applies only {t}.")
PART = {"first": ("before the middle", "at the beginning", "at the start", "in the first half", "that comes first"),
        "second": ("after the middle", "at the end", "in the second half", "that comes last", "that comes second")}
BOTH = ("{T}, {x}. {L}, {y}.", "{X} {t}, and {y} {l}.", "{X} {t}. {L}, {y}.", "First, {x}. Then, {y}.", "{X}, and then {y}.", "{X}. After that, {y}.",
        "Two changes: {t}, {x}; {l}, {y}.", "Before the middle, {x}; after it, {y}.", "{L}, {y}. {T}, {x}.")

HELD_OUT = {
    "first": ("Only the opening is different: {x}.", "{X} in the first half, then carry on exactly as before.",
              "For the first few seconds, {x}; the remainder stays the same.", "{X} at the start. Do not touch what follows.",
              "Just the first half should change: {x}."),
    "second": ("Only the closing stretch is different: {y}.", "Carry on exactly as before in the first half, then {y}.",
               "The first few seconds stay the same; for the remainder, {y}.", "{Y} at the end. Do not touch what comes before.",
               "Just the second half should change: {y}."),
    "both": ("Do this as the opening step: {x}. When it is over, {y}.",),
}
KEPT_OUT = ("opening", "closing", "stretch", "carry on", "exactly", "seconds", "remainder", "touch", "just", "should", "step", "over,")


def low(s):
    return s[:1].lower() + s[1:]


def up(s):
    return s[:1].upper() + s[1:]


def bare(s):
    return s.strip().rstrip(". ")


def wordings(kind):
    """every training sentence of a kind, with {x} / {y} (or {X} / {Y}) left open; sorted, no doubles"""
    if kind == "both":
        every = {w.format(t=t, T=up(t), l=l, L=up(l), x="{x}", X="{X}", y="{y}", Y="{Y}") for w in BOTH for t, l in zip(EARLY, LATE)}
        return sorted(every)
    when, stays = (EARLY, KEEP_LATE) if kind == "first" else (LATE, KEEP_EARLY)
    e, E = ("{x}", "{X}") if kind == "first" else ("{y}", "{Y}")
    return sorted({w.format(t=t, T=up(t), k=k, K=up(k), p=p, e=e, E=E) for w in ONE for t, k, p in itertools.product(when, stays, PART[kind])})


def fill(template, x, y):
    x, y = bare(x), bare(y)
    return template.format(x=low(x), y=low(y), X=up(x), Y=up(y))


class Wide:
    """(kind, x, y, seed) -> one instruction; first the form is drawn, then the words in it, so that no form wins by its number of words"""

    def __init__(self):
        self.forms = {"both": BOTH, "first": ONE, "second": ONE}

    def __call__(self, kind, x, y, seed):
        rng = np.random.default_rng([seed, 77])
        w, pick = self.forms[kind][int(rng.integers(len(self.forms[kind])))], lambda v: v[int(rng.integers(len(v)))]
        if kind == "both":
            q = int(rng.integers(len(EARLY)))
            t, l = EARLY[q], LATE[q]
            return fill(w.format(t=t, T=up(t), l=l, L=up(l), x="{x}", X="{X}", y="{y}", Y="{Y}"), x, y)
        when, stays = (EARLY, KEEP_LATE) if kind == "first" else (LATE, KEEP_EARLY)
        e, E = ("{x}", "{X}") if kind == "first" else ("{y}", "{Y}")
        t, k = pick(when), pick(stays)
        return fill(w.format(t=t, T=up(t), k=k, K=up(k), p=pick(PART[kind]), e=e, E=E), x, y)


def _check():
    has = lambda s: [k for k in KEPT_OUT if re.search(r"\b" + re.escape(k) + (r"" if k.endswith(",") else r"\b"), s.lower())]  # noqa: E731
    for kind in ("first", "second", "both"):
        for w in wordings(kind):
            assert not has(w), w
        for w in HELD_OUT[kind]:
            assert has(w), w


_check()
if __name__ == "__main__":
    say = Wide()
    for kind in ("first", "second", "both"):
        print(f"{kind}: {len(wordings(kind))} training sentences, {len(HELD_OUT[kind])} held out")
        for s in range(12):
            print("   ", say(kind, "Raise the left arm higher.", "turn around slowly", s))
