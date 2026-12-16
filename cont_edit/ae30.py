"""12-16: auto-encoder for the rot30 format (cont_edit/r30.py), so that the editor can work on a compact learned change.

Why: the same network on the same pairs does better in the latent space of an auto-encoder (128 numbers per 0.2 s) than
on raw rot30 frames (256 numbers per 0.13 s); cutting rot30 down linearly to that size loses 1.8 cm in the joints and
3.9 cm in the place. A small variational auto-encoder keeps the format's real rotations and gives compact tokens.

Frames past a clip's end repeat its last frame, and every convolution pads by repeating, so a clip's tokens do not depend
on what else is in the batch. Frames are normalized with one mean per channel and one std per feature group.

    python cont_edit/ae30_train.py ...     trains it
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

DIM = 269


class Res(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm1, self.norm2 = nn.GroupNorm(1, width), nn.GroupNorm(1, width)
        self.conv1 = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation, padding_mode="replicate")
        self.conv2 = nn.Conv1d(width, width, 1)

    def forward(self, x):
        # the norm runs over the channels of one frame: over time it would see the padding
        h = self.conv1(F.silu(frame_norm(self.norm1, x)))
        return x + self.conv2(F.silu(frame_norm(self.norm2, h)))


def frame_norm(norm, x):
    n, c, t = x.shape
    return norm(x.transpose(1, 2).reshape(n * t, c)).reshape(n, t, c).transpose(1, 2)


def stack(width, depth):
    return [Res(width, 3 ** (depth - 1 - k)) for k in range(depth)]


class Auto30(nn.Module):
    def __init__(self, strides=(2, 3), latent=128, width=512, depth=3):
        super().__init__()
        self.strides, self.latent = tuple(strides), latent
        enc, dec = [nn.Conv1d(DIM, width, 3, padding=1, padding_mode="replicate")], []
        for s in self.strides:
            enc += [nn.Conv1d(width, width, s, stride=s), *stack(width, depth)]
        self.enc = nn.Sequential(*enc, nn.Conv1d(width, 2 * latent, 1))
        dec = [nn.Conv1d(latent, width, 3, padding=1, padding_mode="replicate")]
        for s in reversed(self.strides):
            dec += [*stack(width, depth), nn.Upsample(scale_factor=s, mode="nearest"),
                    nn.Conv1d(width, width, 3, padding=1, padding_mode="replicate")]
        self.dec = nn.Sequential(*dec, nn.SiLU(), nn.Conv1d(width, DIM, 3, padding=1, padding_mode="replicate"))
        self.register_buffer("mean", torch.zeros(DIM))
        self.register_buffer("std", torch.ones(DIM))

    @property
    def patch(self):
        p = 1
        for s in self.strides:
            p *= s
        return p

    @staticmethod
    def hold(x, frames):
        """frames past an item's length repeat its last one"""
        if frames is None:
            return x
        at = torch.minimum(torch.arange(x.shape[1], device=x.device)[None], frames.long()[:, None] - 1).clamp(min=0)
        return torch.gather(x, 1, at[..., None].expand(-1, -1, x.shape[-1]))

    def moments(self, x, frames=None):
        x = (self.hold(x.float(), frames) - self.mean) / self.std
        m, logv = self.enc(x.transpose(1, 2)).transpose(1, 2).chunk(2, -1)
        return m, logv.clamp(-12, 6)

    def encode(self, x, frames=None):
        """(N, T, 269) features -> (N, T / patch, latent); T is a multiple of patch"""
        with torch.autocast(x.device.type, enabled=False):
            return self.moments(x, frames)[0]

    def decode(self, z):
        with torch.autocast(z.device.type, enabled=False):
            return self.dec(z.float().transpose(1, 2)).transpose(1, 2) * self.std + self.mean
