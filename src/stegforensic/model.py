"""StegForensic: TransXFuse with frequency-domain embedding ().

The TransXFuse hiding network (CNN + Swin branches, cross-attention fusion, gated secret
injection, U-Net decoder) and reveal network are re-used and fine-tuned from the paper-1
weights. Only the last step changes: instead of writing the residual r directly in pixels,
a modulation network M writes coefficients in a learned frequency domain T, a band
selector B gates them, and r = T^-1(B * M(features)).

  M_d(x) = T_d(out(x)) + Delta_d(x)

where ``out`` is TransXFuse's pre-trained pixel output convolution and Delta_d a strided
convolution initialised at zero. At initialisation (B close to 1) the residual equals the
TransXFuse residual, so fine-tuning starts from the paper-1 operating point.

``domain``: "pixel" (TransXFuse head unchanged), "dct", "dwt" or "hybrid" (both, mixed by a
learned weight a in (0, 1), initialised at 0.5 so r_hybrid = a r_dct + (1-a) r_dwt equals the
pre-trained residual at initialisation when both masks are open).
``band_selector``: False keeps every band open (mask fixed at 1).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn

from transxfuse.models import build_model as build_e1_model
from transxfuse.models.transxfuse import TransXFuse, TransXFuseConfig

from .freq import LearnedTransform, default_band_logits


def decoder_features(dec, feats: List[torch.Tensor]) -> torch.Tensor:
    """TransXFuse UNetDecoder up to (not including) its output convolution."""
    x = feats[-1]
    for up, blk, skip in zip(dec.ups, dec.blocks, reversed(feats[:-1])):
        x = blk(torch.cat([up(x), skip], dim=1))
    return x


def hiding_features(net, cover: torch.Tensor, secrets: torch.Tensor) -> torch.Tensor:
    """Same computation as transxfuse HidingNet.forward, returning decoder features."""
    cfg = net.cfg
    x0 = net.stem(cover * 2.0 - 1.0)
    p = net.secret(secrets * 2.0 - 1.0)
    cf = sf = x0
    feats = []
    for i in range(len(cfg.channels)):
        if net.cnn is not None:
            cf = net.cnn[i](net.cnn_down[i](cf))
        if net.swin is not None:
            sf = net.swin[i](net.swin_down[i](sf))
        if net.cnn is not None and net.swin is not None:
            cf, sf, f = net.fuse[i](cf, sf)
        else:
            f = cf if net.cnn is not None else sf
        f = net.inject[i](f, p[i])
        if net.cnn is not None:
            cf = cf + f if net.swin is not None else f
        if net.swin is not None:
            sf = sf + f if net.cnn is not None else f
        feats.append(f)
    return decoder_features(net.decoder, feats)


@dataclass
class StegForensicConfig:
    n_secrets: int = 1
    domain: str = "hybrid"           # pixel | dct | dwt | hybrid
    band_selector: bool = True
    learn_mixing: bool = True
    band_init: float = 3.0
    txf: Dict[str, Any] = field(default_factory=dict)  # TransXFuseConfig overrides (tiny models in tests)


class FreqHead(nn.Module):
    def __init__(self, kind: str, cin: int, cfg: StegForensicConfig):
        super().__init__()
        self.kind = kind
        self.T = LearnedTransform(kind, cfg.learn_mixing)
        nb, s = self.T.n_bands, self.T.stride
        self.delta = nn.Conv2d(cin, 3 * nb, kernel_size=s, stride=s)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        self.selector = cfg.band_selector
        self.logits = nn.Parameter(default_band_logits(kind, cfg.band_init)) if cfg.band_selector else None

    def mask(self) -> torch.Tensor:
        if self.logits is None:
            return torch.ones(self.T.n_bands, device=self.delta.weight.device)
        return torch.sigmoid(self.logits)

    def forward(self, feat: torch.Tensor, r_pix: torch.Tensor):
        coef = self.T(r_pix) + self.delta(feat).to(r_pix.dtype)
        coef = coef * self.T.band_mask_channels(self.mask()).to(coef.dtype)
        return self.T.inverse(coef), coef


class StegForensic(nn.Module):
    name = "stegforensic"

    def __init__(self, cfg: StegForensicConfig):
        super().__init__()
        if cfg.domain not in ("pixel", "dct", "dwt", "hybrid"):
            raise ValueError(cfg.domain)
        self.cfg = cfg
        self.n_secrets = cfg.n_secrets
        self.txf = TransXFuse(TransXFuseConfig(n_secrets=cfg.n_secrets, **cfg.txf))
        cin = self.txf.cfg.channels[0]
        kinds = {"pixel": [], "dct": ["dct"], "dwt": ["dwt"], "hybrid": ["dct", "dwt"]}[cfg.domain]
        self.heads = nn.ModuleDict({k: FreqHead(k, cin, cfg) for k in kinds})
        self.mix_logit = nn.Parameter(torch.zeros(())) if cfg.domain == "hybrid" else None

    def load_transxfuse(self, state: Dict[str, torch.Tensor]) -> None:
        self.txf.load_state_dict(state, strict=True)

    def hide(self, cover: torch.Tensor, secrets: torch.Tensor):
        net = self.txf.hide_net
        feat = hiding_features(net, cover, secrets)
        r_pix = net.decoder.out(feat)
        aux: Dict[str, Any] = {"coef": {}}
        if not self.heads:
            r = r_pix
        else:
            rs = {}
            for k, head in self.heads.items():
                rs[k], aux["coef"][k] = head(feat, r_pix)
            if self.mix_logit is not None:
                a = torch.sigmoid(self.mix_logit)
                r = a * rs["dct"] + (1 - a) * rs["dwt"]
            else:
                r = next(iter(rs.values()))
        aux["residual"] = r
        return cover + r, aux

    def reveal(self, stego: torch.Tensor) -> torch.Tensor:
        return self.txf.reveal(stego)

    def band_masks(self) -> Dict[str, List[float]]:
        return {k: [float(v) for v in h.mask().detach().cpu()] for k, h in self.heads.items()}


def build_model(spec: Dict[str, Any], n_secrets: int) -> nn.Module:
    if spec.get("kind") == "stegforensic":
        params = {k: v for k, v in spec.items() if k != "kind"}
        return StegForensic(StegForensicConfig(n_secrets=n_secrets, **params))
    return build_e1_model(spec, n_secrets)
