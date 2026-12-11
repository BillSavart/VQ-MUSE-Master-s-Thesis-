"""Target on the source's timeline (12-11).

A and B of a BONES-SEED pair are two takes: the same action happens at different moments, and stretching A uniformly
to B's length only lines up the start and the end. At test time B is unknown, so the output can only follow A's
timing. For edits that are not about timing, the training target is therefore B's poses on A's timeline: B is
resampled along the DTW match of the two takes, so the parts the instruction does not touch line up with A frame by
frame.

warp (len(B),) gives, for every frame of B, the frame of A it matches (non-decreasing; warp_labels.py). It is
inverted to a position in B for every frame of A, smoothed, and B is interpolated there. HumanML3D features hold
per-frame velocities (root rotation and xz velocity, local joint velocities); they are scaled by the local rate
(B frames per output frame) so the recovered motion follows B's path at A's pace. Foot contacts are re-thresholded.
"""
import numpy as np

VEL = np.r_[0:3, 193:259]  # root angular velocity, root xz velocity, 22 local joint velocities
CONTACT = slice(259, 263)


def target_positions(warp, a_len, smooth=9, max_rate=4.0):
    """warp: (len(B),) A frame matched by each B frame -> (a_len,) position in B for each A frame."""
    b_len = len(warp)
    w = np.maximum.accumulate(np.asarray(warp, dtype=np.float64))
    w = w + 1e-4 * np.arange(b_len)  # strictly increasing for the inversion
    pos = np.interp(np.arange(a_len, dtype=np.float64), w, np.arange(b_len, dtype=np.float64))
    if smooth > 1 and a_len > smooth:
        k = np.ones(smooth) / smooth
        pad = smooth // 2
        pos = np.convolve(np.pad(pos, pad, mode="edge"), k, mode="valid")[:a_len]
    pos = np.maximum.accumulate(np.clip(pos, 0, b_len - 1))
    # bound the local rate (a run of A frames matched to one B frame would freeze B; a jump would skip it)
    rate = np.clip(np.diff(pos, prepend=pos[0]), 1.0 / max_rate, max_rate)
    rate[0] = 0.0
    pos = np.clip(np.cumsum(rate) + pos[0], 0, b_len - 1)
    return pos


def warp_target(b, warp, a_len, smooth=9, max_rate=4.0):
    """b: (len(B), 263) raw HumanML3D features of B -> (a_len, 263) B's poses on A's timeline."""
    pos = target_positions(warp, a_len, smooth, max_rate)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(b) - 1)
    t = (pos - lo)[:, None]
    out = (1 - t) * b[lo] + t * b[hi]
    rate = np.gradient(pos) if a_len > 1 else np.ones(1)
    out[:, VEL] *= np.clip(rate, 0.0, max_rate)[:, None]
    out[:, CONTACT] = (out[:, CONTACT] > 0.5).astype(out.dtype)
    return out.astype(b.dtype)
