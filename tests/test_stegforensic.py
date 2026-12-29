import json
import os

import numpy as np
import pytest
import torch

from conftest import CONFIGS

from stegforensic.freq import (FixedDCT, LearnedTransform, band_energy, default_band_weights,
                               dct_basis)
from stegforensic.model import StegForensic, StegForensicConfig
from stegforensic.sa_metrics import auc, p_e, summary
from stegforensic.steganalysers import SRNet, ZhuNet, srm_kernels
from transxfuse.models.transxfuse import TransXFuse, TransXFuseConfig

TINY_TXF = {"channels": [16, 32, 64, 128], "reveal_channels": [16, 32, 64, 128], "head_dim": 16}
SF_TINY = ["model.txf={channels: [16,32,64,128], reveal_channels: [16,32,64,128], head_dim: 16}",
           "train.size=64", "train.batch=2", "train.workers=0", "train.warmup=2", "train.log_every=1",
           "train.steps=4", "val.every=2", "val.groups=4", "val.batch=4", "lpips_pretrained=false",
           "deterministic=true", "adv.start=1", "adv.ramp=1", "eval.coco_groups=4", "eval.div2k_groups=3",
           "eval.batch=4", "eval.channels=[png,jpeg75]"]


def test_dct_basis_orthonormal():
    b = dct_basis().reshape(64, 64)
    assert torch.allclose(b @ b.t(), torch.eye(64), atol=1e-5)


@pytest.mark.parametrize("kind", ["dct", "dwt"])
def test_learned_transform_invertible_and_isometric(kind):
    torch.manual_seed(0)
    T = LearnedTransform(kind)
    with torch.no_grad():
        T.skew.normal_(0, 0.3)
    x = torch.randn(2, 3, 32, 32)
    y = T(x)
    assert torch.allclose(T.inverse(y), x, atol=1e-4)
    assert torch.allclose(y.pow(2).sum(), x.pow(2).sum(), rtol=1e-4)
    e = band_energy(y, kind)
    assert e.shape == (T.n_bands,)


def test_dct_band_layout_matches_energy():
    """A pure DC image puts all energy in band 0."""
    x = torch.ones(1, 3, 16, 16)
    e = band_energy(FixedDCT()(x), "dct")
    assert e[0] > 0 and torch.allclose(e[1:], torch.zeros(63), atol=1e-8)
    w = default_band_weights("dct")
    assert w[0] == 4.0 and w[9] == 1.0 and w[63] == 4.0


@pytest.mark.parametrize("domain", ["pixel", "dct", "dwt", "hybrid"])
def test_stegforensic_starts_at_transxfuse(domain):
    torch.manual_seed(0)
    txf = TransXFuse(TransXFuseConfig(n_secrets=1, **TINY_TXF))
    with torch.no_grad():  # non-zero output conv so the residual is not trivially zero
        txf.hide_net.decoder.out.weight.normal_(0, 0.02)
    sf = StegForensic(StegForensicConfig(n_secrets=1, domain=domain, band_init=30.0, txf=TINY_TXF))
    sf.load_transxfuse(txf.state_dict())
    for h in sf.heads.values():
        with torch.no_grad():
            h.T.skew.normal_(0, 0.2)  # any learned mixing keeps the identity property (T^-1 T = I)
    c, s = torch.rand(2, 3, 64, 64), torch.rand(2, 3, 64, 64)
    a, _ = txf.hide(c, s)
    b, aux = sf.hide(c, s)
    assert torch.allclose(a, b, atol=1e-4)
    assert torch.allclose(txf.reveal(a), sf.reveal(b), atol=1e-5)


def test_band_selector_gets_gradient():
    sf = StegForensic(StegForensicConfig(domain="hybrid", txf=TINY_TXF))
    with torch.no_grad():
        sf.txf.hide_net.decoder.out.weight.normal_(0, 0.02)
    c, s = torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64)
    st, _ = sf.hide(c, s)
    (st - c).pow(2).mean().backward()
    for h in sf.heads.values():
        assert h.logits.grad is not None and h.logits.grad.abs().sum() > 0
        assert h.delta.weight.grad.abs().sum() > 0
    assert sf.mix_logit.grad is not None


def test_srm_kernels_are_high_pass():
    k = srm_kernels()
    assert k.shape == (30, 5, 5)
    assert np.allclose(k.reshape(30, -1).sum(1), 0, atol=1e-6)


@pytest.mark.parametrize("cls", [SRNet, ZhuNet])
def test_detectors_forward_backward(cls):
    d = cls()
    x = torch.rand(4, 3, 64, 64, requires_grad=True)
    y = d(x)
    assert y.shape == (4,)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_sa_metrics():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    s = np.r_[rng.normal(0, 1, 300), rng.normal(1, 1, 300)]
    y = np.r_[np.zeros(300), np.ones(300)]
    assert abs(auc(s, y) - roc_auc_score(y, s)) < 1e-12
    assert 0 < p_e(s, y) < 0.5
    perfect = summary(np.r_[np.zeros(5), np.ones(5)], y[295:305])
    assert perfect["auc"] == 1.0 and perfect["p_e"] == 0.0
    chance = summary(np.zeros(10), np.r_[np.zeros(5), np.ones(5)])
    assert chance["auc"] == 0.5 and chance["p_e"] == 0.5


@pytest.fixture()
def init_dir(tmp_path, monkeypatch):
    d = tmp_path / "init"
    d.mkdir()
    for seed in (0, 1):
        torch.manual_seed(seed)
        m = TransXFuse(TransXFuseConfig(n_secrets=1, **TINY_TXF))
        with torch.no_grad():
            m.hide_net.decoder.out.weight.normal_(0, 0.02)
        torch.save({"model": m.state_dict(), "step": 10000, "config_hash": "tiny"}, d / f"e1_txf_n1-s{seed}_final.pt")
    monkeypatch.setenv("INIT_DIR", str(d))
    return d


def _cfg(name):
    return os.path.join(CONFIGS, f"{name}.yaml")


@pytest.mark.parametrize("cfg", ["e2_sf_full", "e2_abl_pixel", "e2_abl_advnone", "e2_abl_scratch"])
def test_train_sf_smoke_and_eval(run_env, init_dir, cfg):
    from stegforensic.evaluate_sf import main as eval_main
    from stegforensic.train_sf import main as train_main
    assert train_main([_cfg(cfg), "seed=0", *SF_TINY]) == 0
    run = f"{cfg}-s0"
    hist = json.load(open(run_env / "out" / run / "history.json"))
    assert hist[-1]["step"] == 4 and np.isfinite(hist[-1]["total_sf"])
    if cfg != "e2_abl_advnone":
        assert "auc_srnet_online" in hist[-1] and hist[-1]["lam_adv"] > 0
    assert (run_env / "ckpt" / run / "final.pt").exists()
    assert eval_main([_cfg(cfg), "seed=0", *SF_TINY]) == 0
    summ = json.load(open(run_env / "out" / run / "eval" / "summary.json"))
    assert "summary" in summ["checkpoints"]["final"]


def test_train_sf_resume_matches_uninterrupted(run_env, init_dir, monkeypatch):
    from stegforensic.train_sf import main as train_main
    over = [*SF_TINY, "train.steps=4", "val.every=2", "train.workers=0"]
    assert train_main([_cfg("e2_sf_full"), "seed=1", "run=a", *over]) == 0
    a = torch.load(run_env / "ckpt" / "a-s1" / "final.pt", weights_only=False)["model"]
    monkeypatch.setenv("SF_SIMULATE_PREEMPT_AT", "2")
    assert train_main([_cfg("e2_sf_full"), "seed=1", "run=b", *over]) == 99
    monkeypatch.delenv("SF_SIMULATE_PREEMPT_AT")
    assert train_main([_cfg("e2_sf_full"), "seed=1", "run=b", *over]) == 0
    b = torch.load(run_env / "ckpt" / "b-s1" / "final.pt", weights_only=False)["model"]
    for k in a:
        assert torch.allclose(a[k].float(), b[k].float(), atol=1e-5), k


def test_detect_gen_and_train(run_env, init_dir, monkeypatch, tmp_path):
    from stegforensic import detect
    monkeypatch.setattr(detect, "SA_DIR", str(tmp_path / "sa"))
    monkeypatch.setenv("SA_SCALE", "0.0005")
    monkeypatch.setenv("SA_MODEL_OVERRIDES", "model={kind: transxfuse, channels: [16,32,64,128], "
                                             "reveal_channels: [16,32,64,128], head_dim: 16}")
    monkeypatch.setenv("SA_OVERRIDES", "steps=4;pairs_per_batch=2;val_every=2")
    monkeypatch.setattr(detect, "SIZE", 64)
    data = os.environ["DATA_DIR"]
    assert detect.gen("e1_txf_n1-s0", data) == 0
    g = json.load(open(tmp_path / "sa" / "e1_txf_n1-s0" / "gen.json"))
    assert g["sets"]["boss"]["missing"] and g["sets"]["coco"]["n"] >= 2
    assert detect.train("e1_txf_n1-s0", "zhunet", 0, data) == 0
    s = json.load(open(run_env / "out" / "sa-e1_txf_n1-s0-zhunet-s0" / "summary.json"))
    assert 0.0 <= s["test"]["coco"]["auc"] <= 1.0
