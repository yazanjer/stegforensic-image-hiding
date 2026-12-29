"""Fresh steganalysis: stego generation from a frozen hiding model, then a detector trained
from scratch on (cover, stego) pairs and tested on held-out pairs. The detector never saw
the hiding model during its training, and the hiding model never saw this detector.

  python -m stegforensic.detect gen   <hider>          # writes $SA_DIR/<hider>/{train,dval,coco,div2k,boss}.npy
  python -m stegforensic.detect train <hider> <det> [seed]   # det in {srnet, zhunet}

<hider> is "<config>-s<seed>", e.g. e1_txf_n1-s0 (paper-1 weights from $INIT_DIR) or
e2_sf_full-s0 (paper-2 final weights from $CKPT_DIR). The cover sets are fixed and shared by
every hider (``covers`` below); a hider adds only the stego images.

Cover/secret pairs (all 256 x 256, centre crop + bicubic resize as in paper 1):
  train : covers = training split [0, 20000), secrets = training split [50000, 70000)
  dval  : covers = training split [20000, 22000), secrets = [70000, 72000)  (monitoring only)
  coco  : covers = COCO val2017 [0, 2000), secrets = COCO val2017 [2000, 4000)
  div2k : covers = DIV2K valid (100), secrets = COCO val2017 [3900, 4000)
  boss  : covers = BOSSbase 1.01 [0, 1000) grey replicated to RGB, secrets = COCO [0, 1000)
For N > 1 the extra secrets are the next indices of the secret list (cyclic).

Detector training (fixed budget, no selection): pairs in the same mini-batch (16 pairs), joint
random dihedral transform of a pair, Adamax lr 1e-3, x0.1 at 75 % of the steps, bf16 autocast;
the final weights are tested. Output: per-image scores (CSV) and summary (AUC with pair
bootstrap CI, P_E, accuracy at 0, FPR at TPR 0.5, FNR at FPR 0.05) pushed to r/sa-<hider>-<det>-s<seed>.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from transxfuse.channels.real import to_uint8
from transxfuse.data import center_resize, load_rgb, read_split
from transxfuse.utils import config_hash, env_info, load_config, log, push_dir, save_json, seed_everything

from .model import build_model
from .sa_metrics import bootstrap_auc_ci, summary
from .steganalysers import build_detector

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("WORK", "/workspace")
SA_DIR = os.environ.get("SA_DIR", os.path.join(WORK, "sa"))
SIZE = 256
SETS = {  # name: (cover split, cover range, secret split, secret range)
    "train": ("train", (0, 20000), "train", (50000, 70000)),
    "dval": ("train", (20000, 22000), "train", (70000, 72000)),
    "coco": ("coco", (0, 2000), "coco", (2000, 4000)),
    "div2k": ("div2k", (0, 100), "coco", (3900, 4000)),
    "boss": ("boss", (0, 1000), "coco", (0, 1000)),
}


def _scale() -> float:
    """SA_SCALE < 1 shrinks every range (CPU tests)."""
    return float(os.environ.get("SA_SCALE", "1"))


def _range(split_len: int, rng: Tuple[int, int]) -> range:
    s = _scale()
    lo, hi = int(rng[0] * s), int(rng[1] * s)
    if s < 1:
        hi = max(hi, lo + 2)
    if s >= 1 and hi > split_len:
        raise ValueError(f"range {rng} exceeds split of {split_len} images")
    return range(lo, hi)


def _load_set(data_dir: str, split: str, idx: range) -> np.ndarray:
    files = read_split(data_dir, split)
    return np.stack([center_resize(load_rgb(files[i % len(files)]), SIZE) for i in idx])


def covers(data_dir: str, name: str) -> np.ndarray:
    """Cached uint8 (M, 256, 256, 3)."""
    os.makedirs(os.path.join(SA_DIR, "_covers"), exist_ok=True)
    path = os.path.join(SA_DIR, "_covers", f"{name}.npy")
    if os.path.exists(path):
        return np.load(path, mmap_mode="r")
    cs, cr, _, _ = SETS[name]
    if not os.path.exists(os.path.join(data_dir, "splits", f"{cs}.txt")):
        raise FileNotFoundError(cs)
    arr = _load_set(data_dir, cs, _range(len(read_split(data_dir, cs)), cr))
    np.save(path, arr)
    return np.load(path, mmap_mode="r")


def secrets(data_dir: str, name: str, n: int) -> np.ndarray:
    _, _, ss, sr = SETS[name]
    files_len = len(read_split(data_dir, ss))
    base = _range(files_len, sr)
    if n == 1:
        return _load_set(data_dir, ss, base)
    parts = [_load_set(data_dir, ss, range(base.start + k, base.stop + k)) for k in range(n)]
    return np.concatenate(parts, axis=-1)


def hider_spec(hider: str) -> Tuple[str, int, str]:
    cfg_name, _, s = hider.rpartition("-s")
    if cfg_name.startswith("e1_"):
        path = os.path.join(os.environ.get("INIT_DIR", os.path.join(WORK, "init")), f"{hider}_final.pt")
    else:
        path = os.path.join(os.environ.get("CKPT_DIR", os.path.join(WORK, "ckpt")), hider, "final.pt")
    return cfg_name, int(s), path


def load_hider(hider: str, device):
    cfg_name, seed, path = hider_spec(hider)
    cfg = load_config(os.path.join(REPO, "configs", f"{cfg_name}.yaml"), [f"seed={seed}"] + _tiny_overrides())
    n = int(cfg["n_secrets"])
    model = build_model(cfg["model"], n).to(device)
    st = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(st["model"], strict=True)
    model.eval()
    return model, n, {"path": os.path.basename(path), "step": st.get("step"), "config_hash": st.get("config_hash")}


def _tiny_overrides() -> List[str]:
    raw = os.environ.get("SA_MODEL_OVERRIDES", "")
    return [x for x in raw.split(";") if x]


@torch.no_grad()
def gen(hider: str, data_dir: str) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, n, info = load_hider(hider, device)
    out = os.path.join(SA_DIR, hider)
    os.makedirs(out, exist_ok=True)
    report = {"hider": hider, "weights": info, "sets": {}, "env": env_info()}
    torch.manual_seed(1234)
    for name in SETS:
        dst = os.path.join(out, f"{name}.npy")
        try:
            cov = covers(data_dir, name)
        except FileNotFoundError:
            log(f"gen {hider}: set {name} unavailable; skipped (recorded)")
            report["sets"][name] = {"missing": True}
            continue
        if os.path.exists(dst):
            report["sets"][name] = {"n": int(len(cov)), "cached": True}
            continue
        sec = secrets(data_dir, name, n)
        stego = np.lib.format.open_memmap(dst + ".tmp.npy", mode="w+", dtype=np.uint8, shape=cov.shape)
        ps, bs = [], 32
        for i in range(0, len(cov), bs):
            c = torch.from_numpy(np.ascontiguousarray(cov[i:i + bs]).transpose(0, 3, 1, 2)).to(device).float().div_(255)
            s = torch.from_numpy(np.ascontiguousarray(sec[i:i + bs]).transpose(0, 3, 1, 2)).to(device).float().div_(255)
            st, _ = model.hide(c, s)
            u8 = to_uint8(st.float())
            stego[i:i + len(u8)] = u8
            d = (u8.astype(np.float32) - np.asarray(cov[i:i + bs], dtype=np.float32)) / 255.0
            mse = (d ** 2).reshape(len(d), -1).mean(1)
            ps.extend((10 * np.log10(1 / np.maximum(mse, 1e-10))).tolist())
        stego.flush()
        del stego
        os.replace(dst + ".tmp.npy", dst)
        report["sets"][name] = {"n": int(len(cov)), "stego_psnr_mean": float(np.mean(ps)),
                                "identical_to_cover": int(np.sum(np.array(ps) >= 99.9))}
        log(f"gen {hider} {name}: {len(cov)} stego images, mean PSNR {np.mean(ps):.2f} dB")
    save_json(os.path.join(out, "gen.json"), report)
    return 0


def _dihedral(x: torch.Tensor, k: int) -> torch.Tensor:
    if k >= 4:
        x = x.flip(-1)
    return torch.rot90(x, k % 4, dims=(-2, -1))


def _to_t(a: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a).transpose(0, 3, 1, 2)).to(device, non_blocking=True).float().div_(255)


@torch.no_grad()
def score(det, cov: np.ndarray, st: np.ndarray, device, amp: bool, bs: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    det.eval()
    sc, sst = [], []
    for i in range(0, len(cov), bs):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            sc.append(det(_to_t(cov[i:i + bs], device)).float().cpu().numpy())
            sst.append(det(_to_t(st[i:i + bs], device)).float().cpu().numpy())
    det.train()
    return np.concatenate(sc), np.concatenate(sst)


def train(hider: str, det_name: str, seed: int, data_dir: str) -> int:
    cfg = load_config(os.path.join(REPO, "configs", "sa_detector.yaml"), [x for x in os.environ.get("SA_OVERRIDES", "").split(";") if x])
    run = f"sa-{hider}-{det_name}-s{seed}"
    out = os.path.join(os.environ.get("OUT_DIR", os.path.join(WORK, "out")), run)
    if os.path.exists(os.path.join(out, "summary.json")):
        log(f"{run}: already complete")
        return 0
    os.makedirs(out, exist_ok=True)
    seed_everything(seed, False, True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    hd = os.path.join(SA_DIR, hider)
    if not os.path.exists(os.path.join(hd, "train.npy")):
        gen(hider, data_dir)
    ctr, str_ = covers(data_dir, "train"), np.load(os.path.join(hd, "train.npy"), mmap_mode="r")
    cdv, sdv = covers(data_dir, "dval"), np.load(os.path.join(hd, "dval.npy"), mmap_mode="r")
    ctr, str_ = np.asarray(ctr), np.asarray(str_)  # into RAM (20k x 196 KB each, about 4 GB per array)
    det = build_detector(det_name).to(device).to(memory_format=torch.channels_last if amp else torch.contiguous_format)
    opt = torch.optim.Adamax(det.parameters(), lr=cfg["lr"])
    steps, bp = int(cfg["steps"]), int(cfg["pairs_per_batch"])
    g = np.random.default_rng(seed * 7 + 3)
    hist, t0 = [], time.time()
    m = len(ctr)
    perm, pos = g.permutation(m), 0
    for step in range(steps):
        lr = cfg["lr"] * (cfg.get("lr_drop", 0.1) if step >= int(cfg.get("drop_at", 0.75) * steps) else 1.0)
        for pg in opt.param_groups:
            pg["lr"] = lr
        if pos + bp > m:
            perm, pos = g.permutation(m), 0
        idx = np.sort(perm[pos:pos + bp])
        pos += bp
        k = g.integers(0, 8, size=bp)
        c, s = _to_t(ctr[idx], device), _to_t(str_[idx], device)
        x = torch.cat([torch.stack([_dihedral(c[j], int(k[j])) for j in range(bp)]),
                       torch.stack([_dihedral(s[j], int(k[j])) for j in range(bp)])])
        y = torch.cat([torch.zeros(bp), torch.ones(bp)]).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            lg = det(x.contiguous(memory_format=torch.channels_last) if amp else x).float()
        loss = F.binary_cross_entropy_with_logits(lg, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % int(cfg.get("val_every", 1000)) == 0 or step + 1 == steps:
            a, b = score(det, cdv, sdv, device, amp)
            sm = summary(np.r_[a, b], np.r_[np.zeros(len(a)), np.ones(len(b))])
            hist.append({"step": step + 1, "loss": float(loss), "lr": lr, "time": time.time() - t0, **{f"dval_{k}": v for k, v in sm.items()}})
            log(f"{run} {step + 1}/{steps} loss {float(loss):.4f} dval auc {sm['auc']:.4f} P_E {sm['p_e']:.4f} "
                f"{(step + 1) / (time.time() - t0):.2f} it/s")
            save_json(os.path.join(out, "history.json"), hist)
    res = {"run": run, "hider": hider, "detector": det_name, "seed": seed, "config": cfg,
           "config_hash": config_hash(cfg), "hours": (time.time() - t0) / 3600, "env": env_info(),
           "gen": json.load(open(os.path.join(hd, "gen.json"))) if os.path.exists(os.path.join(hd, "gen.json")) else None,
           "test": {}}
    rows = []
    for name in ("coco", "div2k", "boss"):
        sp = os.path.join(hd, f"{name}.npy")
        try:
            cov = covers(data_dir, name)
        except FileNotFoundError:
            continue
        if not os.path.exists(sp):
            continue
        a, b = score(det, cov, np.load(sp, mmap_mode="r"), device, amp)
        y = np.r_[np.zeros(len(a)), np.ones(len(b))]
        sm = summary(np.r_[a, b], y)
        sm["auc_ci95"] = bootstrap_auc_ci(np.r_[a, b], y, np.r_[np.arange(len(a)), np.arange(len(b))])
        res["test"][name] = sm
        rows += [{"set": name, "index": i, "cover_score": float(a[i]), "stego_score": float(b[i])} for i in range(len(a))]
        log(f"{run} TEST {name}: AUC {sm['auc']:.4f} {sm['auc_ci95']} P_E {sm['p_e']:.4f}")
    with open(os.path.join(out, "scores.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["set", "index", "cover_score", "stego_score"])
        w.writeheader()
        w.writerows(rows)
    save_json(os.path.join(out, "summary.json"), res)
    torch.save({"model": det.state_dict(), "run": run}, os.path.join(out, "detector.pth.bin"))
    push_dir(f"r/{run}", out)
    return 0


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    data_dir = os.environ.get("DATA_DIR", os.path.join(WORK, "data"))
    if argv[0] == "gen":
        return gen(argv[1], data_dir)
    if argv[0] == "train":
        return train(argv[1], argv[2], int(argv[3]) if len(argv) > 3 else 0, data_dir)
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
