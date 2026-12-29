"""Deep steganalysers used as adversaries during StegForensic training and as fresh detectors
afterwards. Both are re-implemented from the papers for 3-channel 8-bit input; each outputs
one logit (positive = stego).

* SRNet (Boroumand, Chen and Fridrich, IEEE TIFS 2019): 12 layers, no pooling in the first
  seven, residual layers 3-11, global average pooling, fully connected output. Layer types
  1-4 and filter counts follow Fig. 1 of the paper; the first layer takes 3 channels.
* ZhuNet (Zhang, Zhu and Liu, IEEE TIFS 2019): 30 SRM high-pass filters (trainable,
  applied per colour plane), two depth-wise separable convolution blocks, four base blocks
  (conv-BN-ReLU-average pooling), spatial pyramid pooling (1, 2, 4) and two fully connected
  layers. Normalisation of the SRM kernels follows the residual order (Fridrich and
  Kodovsky, 2012).
"""
from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# SRNet
# --------------------------------------------------------------------------- #
class _T1(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class _T2(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(_T1(c, c), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return x + self.body(x)


class _T3(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(_T1(cin, cout), nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout),
                                  nn.AvgPool2d(3, 2, 1))
        self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, 2, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return self.body(x) + self.short(x)


class SRNet(nn.Module):
    name = "srnet"

    def __init__(self, cin: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            _T1(cin, 64), _T1(64, 16),
            *[_T2(16) for _ in range(5)],
            _T3(16, 16), _T3(16, 64), _T3(64, 128), _T3(128, 256),
            _T1(256, 512), nn.Conv2d(512, 512, 3, 1, 1, bias=False), nn.BatchNorm2d(512),
        )
        self.fc = nn.Linear(512, 1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        nn.init.normal_(self.fc.weight, std=0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x in [0, 1]; scaled to [0, 255] as in the original (8-bit pixel values)."""
        h = self.features(x * 255.0)
        return self.fc(h.mean(dim=(2, 3))).squeeze(1)


# --------------------------------------------------------------------------- #
# SRM kernels (30)
# --------------------------------------------------------------------------- #
def _embed(k: np.ndarray) -> np.ndarray:
    out = np.zeros((5, 5), dtype=np.float64)
    h, w = k.shape
    t, l = (5 - h) // 2, (5 - w) // 2
    out[t:t + h, l:l + w] = k
    return out


def srm_kernels() -> np.ndarray:
    """(30, 5, 5): 8 first-order, 4 second-order, 8 third-order, SQUARE 3x3, SQUARE 5x5,
    4 EDGE 3x3 and 4 EDGE 5x5 residual filters."""
    ks: List[np.ndarray] = []
    dirs8 = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for dy, dx in dirs8:  # first order: x[n+d] - x[n]
        k = np.zeros((5, 5))
        k[2, 2] = -1
        k[2 + dy, 2 + dx] = 1
        ks.append(k)
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:  # second order: x[n-d] - 2x[n] + x[n+d]
        k = np.zeros((5, 5))
        k[2, 2] = -2
        k[2 + dy, 2 + dx] = 1
        k[2 - dy, 2 - dx] = 1
        ks.append(k / 2)
    for dy, dx in dirs8:  # third order: -x[n-d] + 3x[n] - 3x[n+d] + x[n+2d]
        k = np.zeros((5, 5))
        k[2 - dy, 2 - dx] = -1
        k[2, 2] = 3
        k[2 + dy, 2 + dx] = -3
        k[2 + 2 * dy, 2 + 2 * dx] = 1
        ks.append(k / 3)
    sq3 = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float64)
    sq5 = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2],
                    [-1, 2, -2, 2, -1]], dtype=np.float64)
    ks.append(_embed(sq3) / 4)
    ks.append(sq5 / 12)
    e3 = sq3.copy()
    e3[2, :] = 0
    e5 = sq5.copy()
    e5[3:, :] = 0
    for r in range(4):
        ks.append(_embed(np.rot90(e3, r)) / 4)
    for r in range(4):
        ks.append(np.rot90(e5, r) / 12)
    out = np.stack(ks)
    assert out.shape == (30, 5, 5)
    return out.astype(np.float32)


class _TLU(nn.Module):
    def __init__(self, t: float = 3.0):
        super().__init__()
        self.t = t

    def forward(self, x):
        return x.clamp(-self.t, self.t)


class ZhuNet(nn.Module):
    name = "zhunet"

    def __init__(self, cin: int = 3):
        super().__init__()
        k = torch.from_numpy(srm_kernels())  # (30, 5, 5)
        self.pre = nn.Conv2d(cin, 30 * cin, 5, 1, 2, groups=cin, bias=False)
        with torch.no_grad():
            self.pre.weight.copy_(k.unsqueeze(1).repeat(cin, 1, 1, 1))
        c0 = 30 * cin
        # separable convolution blocks: point-wise group conv, |x|, BN, ReLU; depth-wise 3x3, BN, ReLU
        self.sep1 = nn.Sequential(nn.Conv2d(c0, 60, 1, groups=30, bias=False))
        self.sep1b = nn.Sequential(nn.BatchNorm2d(60), nn.ReLU(inplace=True),
                                   nn.Conv2d(60, 60, 3, 1, 1, groups=60, bias=False), nn.BatchNorm2d(60))
        self.sep2 = nn.Sequential(nn.Conv2d(60, 60, 1, groups=30, bias=False), nn.BatchNorm2d(60), nn.ReLU(inplace=True),
                                  nn.Conv2d(60, 60, 3, 1, 1, groups=60, bias=False), nn.BatchNorm2d(60))
        self.base = nn.Sequential(
            self._block(60, 32, pool=True), self._block(32, 32, pool=True),
            self._block(32, 64, pool=True), self._block(64, 128, pool=False))
        self.fc = nn.Sequential(nn.Linear(128 * (1 + 4 + 16), 1024), nn.ReLU(inplace=True), nn.Linear(1024, 1))
        self.tlu = _TLU(3.0)

    @staticmethod
    def _block(cin, cout, pool):
        layers = [nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
        if pool:
            layers.append(nn.AvgPool2d(5, 2, 2))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tlu(self.pre(x * 255.0))
        h = self.sep1b(self.sep1(h).abs())
        h = h + self.sep2(h)
        h = self.base(h)
        spp = [F.adaptive_avg_pool2d(h, s).flatten(1) for s in (1, 2, 4)]
        return self.fc(torch.cat(spp, 1)).squeeze(1)


def build_detector(name: str) -> nn.Module:
    if name == "srnet":
        return SRNet()
    if name == "zhunet":
        return ZhuNet()
    raise ValueError(f"unknown detector {name!r}")
