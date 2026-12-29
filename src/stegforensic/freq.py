"""Learned frequency transforms, band selector and sub-band weights for StegForensic.

Each transform T is an exactly invertible map from a (B, 3, H, W) residual to coefficient
planes, composed of a fixed orthonormal analysis followed by a learned orthogonal mixing
of the coefficient channels (identity at initialisation):

  "dct": 8x8 block DCT-II per colour plane -> (B, 3*64, H/8, W/8), band index = 8u + v
  "dwt": one-level Haar per colour plane   -> (B, 3*4,  H/2, W/2), bands [LL, HL, LH, HH]

Because both stages are orthogonal, T^-1 = T^T and ||T(r)|| = ||r||, so energy penalties
in the coefficient domain are penalties on the pixel residual with a frequency weighting.

The band selector B holds one logit per band (shared by the three colour planes); its mask
sigmoid(logit) multiplies the coefficients written by the modulation network. The sub-band
weighted penalty L_freq = sum_b w_b * mean(c_b^2) uses fixed weights w_b that are high for
the lowest (visible) and highest (fragile, most detectable) bands and low for mid bands.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from transxfuse.models.invertible import dwt, iwt


def dct_basis(n: int = 8) -> torch.Tensor:
    """(n*n, 1, n, n) orthonormal DCT-II basis; filter index 8u + v (u vertical frequency)."""
    k = torch.arange(n, dtype=torch.float64)
    c = torch.cos(math.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))  # (freq, pos)
    c[0] *= 1 / math.sqrt(2)
    c *= math.sqrt(2 / n)
    basis = torch.einsum("ux,vy->uvxy", c, c).reshape(n * n, 1, n, n)
    return basis.float()


def zigzag_radius(n: int = 8) -> torch.Tensor:
    """u + v for each DCT band (0 = DC, 2n-2 = highest), index 8u + v."""
    u, v = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    return (u + v).reshape(-1).float()


class FixedDCT(nn.Module):
    def __init__(self, n: int = 8):
        super().__init__()
        self.n = n
        self.register_buffer("w", dct_basis(n), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        y = F.conv2d(x.reshape(b * c, 1, h, w), self.w.to(x.dtype), stride=self.n)
        return y.reshape(b, c * self.n * self.n, h // self.n, w // self.n)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        b, cb, h, w = y.shape
        c = cb // (self.n * self.n)
        x = F.conv_transpose2d(y.reshape(b * c, self.n * self.n, h, w), self.w.to(y.dtype), stride=self.n)
        return x.reshape(b, c, h * self.n, w * self.n)


class FixedHaar(nn.Module):
    """Wraps transxfuse's orthonormal Haar (bands [LL, HL, LH, HH] stacked over colour)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return dwt(x)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        return iwt(y)


def _band_to_channels(per_band: torch.Tensor, n_bands: int, layout: str) -> torch.Tensor:
    """Expand a (n_bands,) vector to the coefficient channel order of the transform."""
    if layout == "dct":  # (B, 3*64): colour-major
        return per_band.repeat(3)
    # dwt: (B, 4*3): band-major ([LL r,g,b, HL r,g,b, ...])
    return per_band.repeat_interleave(3)


class LearnedTransform(nn.Module):
    """T = Q o A where A is a fixed orthonormal analysis and Q an orthogonal per-colour
    mixing of the band channels, parametrised as exp(K - K^T) (identity at K = 0)."""

    def __init__(self, kind: str, learn_mixing: bool = True):
        super().__init__()
        if kind not in ("dct", "dwt"):
            raise ValueError(kind)
        self.kind = kind
        self.analysis = FixedDCT() if kind == "dct" else FixedHaar()
        self.n_bands = 64 if kind == "dct" else 4
        self.stride = 8 if kind == "dct" else 2
        self.learn_mixing = learn_mixing
        self.skew = nn.Parameter(torch.zeros(self.n_bands, self.n_bands)) if learn_mixing else None

    def _q(self) -> torch.Tensor:
        a = self.skew - self.skew.t()
        return torch.linalg.matrix_exp(a.float())

    def _mix(self, y: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        b, cb, h, w = y.shape
        if self.kind == "dct":  # (B, 3, 64, H, W)
            y5 = y.reshape(b, 3, self.n_bands, h, w)
            return torch.einsum("ij,bcjhw->bcihw", q.to(y.dtype), y5).reshape(b, cb, h, w)
        y5 = y.reshape(b, self.n_bands, 3, h, w)
        return torch.einsum("ij,bjchw->bichw", q.to(y.dtype), y5).reshape(b, cb, h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.analysis(x)
        return self._mix(y, self._q()) if self.learn_mixing else y

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        if self.learn_mixing:
            y = self._mix(y, self._q().t())
        return self.analysis.inverse(y)

    def band_mask_channels(self, per_band: torch.Tensor) -> torch.Tensor:
        return _band_to_channels(per_band, self.n_bands, self.kind).view(1, -1, 1, 1)


def default_band_weights(kind: str, low: float = 4.0, mid: float = 1.0, high: float = 4.0) -> torch.Tensor:
    """Fixed L_freq weights. DCT: radius u+v in {0,1} -> low, 2..7 -> mid, >= 8 -> high (linear
    ramp from mid to high over 8..14). DWT: LL -> low, HL/LH -> mid, HH -> high."""
    if kind == "dct":
        r = zigzag_radius()
        w = torch.full_like(r, mid)
        w[r <= 1] = low
        hi = r >= 8
        w[hi] = mid + (high - mid) * (r[hi] - 7) / 7
        return w
    return torch.tensor([low, mid, mid, high])


def default_band_logits(kind: str, init: float = 3.0) -> torch.Tensor:
    """Band-selector initial logits: every band open (sigmoid(3) = 0.95), so at initialisation the
    frequency residual reproduces the TransXFuse pixel residual up to a 5 % scale."""
    n = 64 if kind == "dct" else 4
    return torch.full((n,), float(init))


def band_energy(coef: torch.Tensor, kind: str) -> torch.Tensor:
    """Mean squared coefficient per band, (n_bands,)."""
    b, cb, h, w = coef.shape
    if kind == "dct":
        return coef.reshape(b, 3, 64, h, w).pow(2).mean(dim=(0, 1, 3, 4))
    return coef.reshape(b, 4, 3, h, w).pow(2).mean(dim=(0, 2, 3, 4))


def check_divisible(size: Tuple[int, int], stride: int) -> None:
    if size[0] % stride or size[1] % stride:
        raise ValueError(f"image size {size} not divisible by {stride}")
