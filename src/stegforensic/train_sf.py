"""StegForensic fine-tuning: hiding/reveal networks against jointly trained steganalysers
(three-player game: hider, SRNet adversary, ZhuNet adversary).

Each step (batch of B covers, N secrets):
  1. hider forward: stego = cover + r; reveal through the 8-bit (STE) and differentiable-JPEG
     paths exactly as in paper 1 (transxfuse.losses.TransXFuseLoss, full objective).
  2. adversary update: every enabled detector D takes one step on (cover -> 0, stego8 -> 1),
     binary cross-entropy, stego detached.
  3. hider update: L = L_E1 + lam_freq * L_freq + lam_adv(t) * mean_D BCE(D(stego8), 0),
     where L_freq is the sub-band-weighted coefficient energy (stegforensic.freq) and
     lam_adv(t) is 0 for ``adv.start`` steps (detectors warm up on the paper-1 operating
     point), then ramps linearly to ``adv.weight`` over ``adv.ramp`` steps.
The detectors see the 8-bit stego image, i.e. what a saved PNG holds.

Rules fixed in PREREGISTRATION.md: fixed step budget, AdamW + warm-up + cosine for the hider,
Adamax (lr 1e-3, SRNet paper) for detectors, the FINAL checkpoint is the reported model (no
selection), validation is for monitoring only. Kill rules as in paper 1.

Usage: python -m stegforensic.train_sf configs/e2_sf_full.yaml seed=0 [train.steps=500]
Env: INIT_DIR (paper-1 checkpoints: <INIT_DIR>/<init_run>-s<seed>_final.pt), DATA_DIR, OUT_DIR, CKPT_DIR.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from transxfuse.channels.diffjpeg import diff_jpeg, quantize_8bit
from transxfuse.channels.real import apply_channel
from transxfuse.data import EvalSet, RandomCropDataset, read_split, split_batch
from transxfuse.losses import build_loss
from transxfuse.metrics import psnr
from transxfuse.models import count_params
from transxfuse.train import EpochBatchSampler, curriculum, lr_at
from transxfuse.utils import (atomic_torch_save, config_hash, env_info, load_config, log, push_dir,
                              save_json, seed_everything)

from .freq import FixedDCT, band_energy, default_band_weights
from .model import StegForensic, build_model
from .sa_metrics import auc
from .steganalysers import build_detector

EXIT_OK, EXIT_NAN = 0, 3


def freq_penalty(model, aux, weights: Dict[str, torch.Tensor], dct: FixedDCT) -> torch.Tensor:
    """Sub-band-weighted energy, normalised by the mean weight (pixel-MSE scale)."""
    terms = []
    coefs = aux.get("coef") or {}
    if not coefs:  # pixel domain: penalise the residual through the fixed DCT
        coefs = {"dct": dct(aux["residual"].float())}
    for kind, c in coefs.items():
        w = weights[kind].to(c.device)
        terms.append((w * band_energy(c.float(), kind)).mean() / w.mean())
    return torch.stack(terms).mean()


def adv_weight(step: int, a: Dict) -> float:
    if not a.get("detectors"):
        return 0.0
    start, ramp, wmax = int(a.get("start", 0)), int(a.get("ramp", 0)), float(a.get("weight", 0.0))
    if step < start:
        return 0.0
    if ramp > 0 and step < start + ramp:
        return wmax * (step - start + 1) / ramp
    return wmax


def init_from_e1(model, cfg, seed: int, device) -> str:
    init = cfg.get("init", {})
    if init.get("from", "e1") == "scratch":
        return "scratch"
    run = f"{init.get('run', 'e1_txf_n1')}-s{seed}"
    tag = init.get("checkpoint", "final")
    path = os.path.join(os.environ.get("INIT_DIR", os.path.join(os.environ.get("WORK", "/workspace"), "init")),
                        f"{run}_{tag}.pt")
    st = torch.load(path, map_location=device, weights_only=False)
    target = model.txf if isinstance(model, StegForensic) else model
    target.load_state_dict(st["model"], strict=True)
    return f"{run}_{tag} (step {st.get('step')}, config_hash {st.get('config_hash')})"


@torch.no_grad()
def validate(model, dets, vset: EvalSet, n: int, device, jpeg_q: int, batch: int = 16) -> Dict[str, float]:
    model.eval()
    for d in dets.values():
        d.eval()
    acc: Dict[str, List[torch.Tensor]] = {"stego_psnr": [], "rec_psnr_png": [], "rec_psnr_jpeg": []}
    sc: Dict[str, List[np.ndarray]] = {k: [] for k in dets}
    for _, cover, secrets in vset.batches(n, batch, device):
        stego, _ = model.hide(cover, secrets)
        stego = stego.float()
        s8 = apply_channel(stego, "png")
        acc["stego_psnr"].append(psnr(s8, cover))
        for ch, key in (("png", "rec_psnr_png"), ("jpeg", "rec_psnr_jpeg")):
            x = apply_channel(stego, ch, jpeg_q if ch == "jpeg" else None)
            rec = model.reveal(x).float()
            acc[key].append(torch.stack([psnr(rec[:, 3 * k:3 * k + 3], secrets[:, 3 * k:3 * k + 3]) for k in range(n)]).mean(0))
        for k, d in dets.items():
            sc[k].append(torch.cat([d(cover), d(s8)]).float().cpu().numpy())
    out = {k: float(torch.cat(v).mean()) for k, v in acc.items()}
    for k, parts in sc.items():
        y = np.concatenate([np.r_[np.zeros(len(p) // 2), np.ones(len(p) // 2)] for p in parts])
        out[f"auc_{k}_online"] = auc(np.concatenate(parts), y)
    model.train()
    for d in dets.values():
        d.train()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    seed = int(cfg.get("seed", 0))
    run = f"{cfg.get('run') or os.path.splitext(os.path.basename(args.config))[0]}-s{seed}"
    work = os.environ.get("WORK", "/workspace")
    data_dir = os.environ.get("DATA_DIR", os.path.join(work, "data"))
    out_dir = os.path.join(os.environ.get("OUT_DIR", os.path.join(work, "out")), run)
    ckpt_dir = os.path.join(os.environ.get("CKPT_DIR", os.path.join(work, "ckpt")), run)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    seed_everything(seed, cfg.get("deterministic", False), cfg.get("cudnn_benchmark", True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mem_fmt = torch.channels_last if cfg.get("channels_last", False) and device.type == "cuda" else torch.contiguous_format
    t, v, n, a = cfg["train"], cfg["val"], int(cfg["n_secrets"]), cfg.get("adv", {})
    chash = config_hash(cfg)

    model = build_model(cfg["model"], n).to(device)
    kind = "transxfuse"  # objective: TransXFuse's (paper 1) for every StegForensic variant
    loss_fn = build_loss(kind, cfg.get("loss", {}), cfg.get("lpips_pretrained", True)).to(device)
    loss_fn.cover_scale = 1.0
    dets = torch.nn.ModuleDict({d: build_detector(d) for d in a.get("detectors", [])}).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=t["lr"],
                            betas=tuple(t.get("betas", (0.9, 0.999))), eps=t.get("eps", 1e-8),
                            weight_decay=t.get("weight_decay", 0.0))
    dopt = {k: torch.optim.Adamax(d.parameters(), lr=float(a.get("lr", 1e-3))) for k, d in dets.items()}
    fw = {k: default_band_weights(k, *cfg.get("freq", {}).get("weights", [4.0, 1.0, 4.0])) for k in ("dct", "dwt")}
    lam_f = float(cfg.get("freq", {}).get("weight", 0.0))
    dct = FixedDCT().to(device)

    start, history, resume_rng, init_desc = 0, [], None, None
    last, final = os.path.join(ckpt_dir, "last.pt"), os.path.join(ckpt_dir, "final.pt")
    if os.path.exists(final) and torch.load(final, map_location="cpu", weights_only=False).get("config_hash") == chash:
        log(f"{run} already complete (final.pt present); nothing to do")
        return EXIT_OK
    if os.path.exists(last):
        st = torch.load(last, map_location=device, weights_only=False)
        if st.get("config_hash") != chash:
            log(f"refusing to resume {run}: config hash mismatch")
            return 2
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        for k in dets:
            dets[k].load_state_dict(st["dets"][k])
            dopt[k].load_state_dict(st["dopt"][k])
        start, history, resume_rng, init_desc = st["step"], st["history"], st["torch_rng"], st.get("init")
        log(f"resumed {run} at step {start}")
    else:
        init_desc = init_from_e1(model, cfg, seed, device)
    model = model.to(memory_format=mem_fmt)
    scratch = cfg.get("init", {}).get("from", "e1") == "scratch"

    train_files = read_split(data_dir, "train")
    per_step = t["batch"] * (n + 1)
    ds = RandomCropDataset(train_files, t["size"], seed + 1000)  # crops differ from the paper-1 run
    loader = DataLoader(ds, batch_sampler=EpochBatchSampler(len(ds), per_step, seed + 1000, start),
                        num_workers=t.get("workers", 8), pin_memory=device.type == "cuda",
                        persistent_workers=t.get("workers", 8) > 0, prefetch_factor=4 if t.get("workers", 8) > 0 else None,
                        generator=torch.Generator().manual_seed(seed))
    vset = EvalSet("val", read_split(data_dir, "val"), t["size"], v.get("groups"), os.path.join(data_dir, "cache"))
    qgen = torch.Generator().manual_seed(seed * 31 + 7)
    for _ in range(start):
        torch.randint(t["q_lo"], t["q_hi"] + 1, (t["batch"],), generator=qgen)
    amp = device.type == "cuda" and cfg.get("precision", "bf16") == "bf16"
    meta = {"run": run, "config": cfg, "config_hash": chash, "env": env_info(), "params": count_params(model),
            "detector_params": {k: count_params(d) for k, d in dets.items()}, "init": init_desc,
            "train_images": len(train_files), "val": vset.describe()}
    save_json(os.path.join(out_dir, "meta.json"), meta)
    log(f"{run}: {meta['params'] / 1e6:.2f} M params, init {init_desc}, detectors {list(dets)}")

    status, nonfinite = "running", 0
    t0, s0 = time.time(), start
    it = iter(loader)
    if resume_rng is not None:
        torch.random.set_rng_state(resume_rng.to("cpu", torch.uint8))
    model.train()
    step = start
    chunks = max(1, int(t.get("micro_batches", 1)))
    while step < t["steps"]:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, t)
        imgs = next(it).to(device, non_blocking=True)
        cover_all, secrets_all = split_batch(imgs, n)
        cover_all = cover_all.contiguous(memory_format=mem_fmt)
        secrets_all = secrets_all.contiguous(memory_format=mem_fmt)
        q_all = torch.randint(t["q_lo"], t["q_hi"] + 1, (cover_all.shape[0],), generator=qgen).to(device)
        lam_a = adv_weight(step, a)
        if scratch:  # paper-1 warm-up objective for a network that starts from random weights
            loss_fn.cover_scale = curriculum(step, t.get("curriculum", {}))
        opt.zero_grad(set_to_none=True)
        acc: Dict[str, float] = {}
        stego8_all = []
        bad = False
        for cover, secrets, q in zip(cover_all.chunk(chunks), secrets_all.chunk(chunks), q_all.chunk(chunks)):
            wgt = cover.shape[0] / cover_all.shape[0]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                stego, aux = model.hide(cover, secrets)
            stego = stego.float()
            s8 = quantize_8bit(stego)
            jpeg_in = diff_jpeg(stego, q, t.get("jpeg_round", "cubic"))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                rec = model.reveal(torch.cat([s8, jpeg_in], 0)).float()
            rec_d = {"clean": rec[: cover.shape[0]], "jpeg": rec[cover.shape[0]:]}
            terms = loss_fn(cover, secrets, stego, {"residual": aux["residual"].float()}, rec_d)
            terms["freq"] = freq_penalty(model, aux, fw, dct) if lam_f > 0 else cover.new_zeros(())
            if lam_a > 0:
                # detectors score the stego batch with their running BatchNorm statistics (eval
                # mode), as at test time; a train-mode pass over an all-stego batch would let the
                # hider exploit batch statistics instead of the detector's decision function
                for d in dets.values():
                    d.eval()
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    logits = [d(s8).float() for d in dets.values()]
                for d in dets.values():
                    d.train()
                terms["adv"] = torch.stack([F.binary_cross_entropy_with_logits(lg, torch.zeros_like(lg)) for lg in logits]).mean()
            else:
                terms["adv"] = cover.new_zeros(())
            total = terms["total"] + lam_f * terms["freq"] + lam_a * terms["adv"]
            terms["total_sf"] = total
            if not torch.isfinite(total):
                bad = True
                break
            (total * wgt).backward()
            stego8_all.append(s8.detach())
            for k, val in terms.items():
                acc[k] = acc.get(k, 0.0) + float(val.detach()) * wgt
        if bad:
            status = "killed_nan"
            log(f"{run}: non-finite loss at step {step}; killed")
            break
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), t.get("clip", 1.0))
        nonfinite = nonfinite + 1 if not torch.isfinite(gn) else 0
        if nonfinite >= int(t.get("kill_nonfinite_grad", 20)):
            status = "killed_diverged"
            log(f"{run}: gradient norm non-finite for {nonfinite} steps; killed")
            break
        opt.step()
        # detectors are updated after the hider step on the same (detached) stego batch; their
        # parameters received no gradient from the hider loss (zeroed here before their step)
        s8_full = torch.cat(stego8_all, 0)
        for k, d in dets.items():
            dopt[k].zero_grad(set_to_none=True)
            dl = 0.0
            for c, s in zip(cover_all.chunk(chunks), s8_full.chunk(chunks)):
                # cover and stego in ONE forward pass: separate passes give each class its own
                # BatchNorm batch statistics, which the detector can separate trivially (fixed
                # after pilot 1 on 17 Dec 2026, where online AUCs stayed near 0.5 at train loss ~0)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    lg = d(torch.cat([c, s])).float()
                y = torch.cat([torch.zeros(c.shape[0]), torch.ones(s.shape[0])]).to(device)
                ld = F.binary_cross_entropy_with_logits(lg, y) * (c.shape[0] / cover_all.shape[0])
                ld.backward()
                dl += float(ld.detach())
            dopt[k].step()
            acc[f"det_{k}"] = dl
        step += 1
        if step % t.get("log_every", 100) == 0:
            rate = (step - s0) / max(1e-6, time.time() - t0)
            log(f"{run} step {step}/{t['steps']} L {acc['total_sf']:.5f} freq {acc['freq']:.2e} adv {acc['adv']:.3f} "
                f"lam_a {lam_a:.4f} " + " ".join(f"{k} {acc[k]:.3f}" for k in acc if k.startswith("det_")) + f" {rate:.2f} it/s")
        if step % v["every"] == 0 or step == t["steps"]:
            vm = validate(model, dets, vset, n, device, v["jpeg_q"], v.get("batch", 16))
            masks = model.band_masks() if isinstance(model, StegForensic) else {}
            line = {"step": step, "time": time.time(), "lr": opt.param_groups[0]["lr"], "lam_adv": lam_a,
                    **acc, **vm, "band_masks": masks,
                    "mix": float(torch.sigmoid(model.mix_logit.detach())) if getattr(model, "mix_logit", None) is not None else None}
            history.append(line)
            atomic_torch_save(last, {"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                                     "dets": {k: d.state_dict() for k, d in dets.items()},
                                     "dopt": {k: o.state_dict() for k, o in dopt.items()}, "history": history,
                                     "torch_rng": torch.random.get_rng_state(), "config_hash": chash, "init": init_desc})
            save_json(os.path.join(out_dir, "history.json"), history)
            rate = (step - s0) / max(1e-6, time.time() - t0)
            save_json(os.path.join(out_dir, "status.json"), {
                "run": run, "status": status, "step": step, "steps": t["steps"], "it_per_s": rate,
                "eta_h": (t["steps"] - step) / max(rate, 1e-6) / 3600, "val": vm,
                "peak_mem_gb": (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else None,
                "time": time.time()})
            log(f"{run} VAL {step}: stego {vm['stego_psnr']:.2f} rec {vm['rec_psnr_png']:.2f} "
                f"rec-j{v['jpeg_q']} {vm['rec_psnr_jpeg']:.2f} " +
                " ".join(f"{k} {val:.3f}" for k, val in vm.items() if k.startswith("auc_")))
            push_dir(f"r/{run}", out_dir)
            if os.environ.get("SF_SIMULATE_PREEMPT_AT") == str(step):
                return 99
    if status == "running":
        status = "finished"
    atomic_torch_save(final, {"model": model.state_dict(), "step": step, "config_hash": chash, "status": status,
                              "dets": {k: d.state_dict() for k, d in dets.items()}, "init": init_desc})
    save_json(os.path.join(out_dir, "status.json"), {"run": run, "status": status, "step": step, "steps": t["steps"],
                                                     "time": time.time(),
                                                     "hours": (time.time() - t0) / 3600})
    push_dir(f"r/{run}", out_dir)
    return EXIT_NAN if status.startswith("killed") else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
