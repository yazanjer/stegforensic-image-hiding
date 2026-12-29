"""Detection metrics for steganalysis (label 1 = stego, 0 = cover; higher score = stego)."""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.stats import rankdata


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic (ties get half credit)."""
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def roc_points(scores: np.ndarray, labels: np.ndarray):
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels).astype(bool)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    distinct = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[distinct]
    fp = np.cumsum(~y)[distinct]
    tpr = np.r_[0.0, tp / max(1, y.sum())]
    fpr = np.r_[0.0, fp / max(1, (~y).sum())]
    return fpr, tpr


def p_e(scores: np.ndarray, labels: np.ndarray) -> float:
    """Minimal total error under equal priors, min over thresholds of (P_FA + P_MD) / 2."""
    fpr, tpr = roc_points(scores, labels)
    return float(np.min((fpr + (1 - tpr)) / 2))


def fpr_at_tpr(scores: np.ndarray, labels: np.ndarray, tpr_target: float = 0.5) -> float:
    fpr, tpr = roc_points(scores, labels)
    ok = tpr >= tpr_target
    return float(fpr[ok].min()) if ok.any() else 1.0


def summary(scores: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    return {"n": int(len(s)), "auc": auc(s, y), "p_e": p_e(s, y), "acc": float(((s > 0) == (y == 1)).mean()),
            "fpr_at_tpr50": fpr_at_tpr(s, y, 0.5), "fnr_at_fpr05": _fnr_at_fpr(s, y, 0.05)}


def _fnr_at_fpr(scores, labels, fpr_target):
    fpr, tpr = roc_points(scores, labels)
    ok = fpr <= fpr_target
    return float(1 - tpr[ok].max()) if ok.any() else 1.0


def bootstrap_auc_ci(scores, labels, pair_index=None, n_boot: int = 2000, seed: int = 0):
    """Percentile 95% CI of the AUC; resamples cover/stego pairs jointly when ``pair_index``
    (one id per sample, shared by a cover and its stego) is given."""
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    rng = np.random.default_rng(seed)
    if pair_index is None:
        idx_groups = [np.array([i]) for i in range(len(s))]
    else:
        pi = np.asarray(pair_index)
        idx_groups = [np.where(pi == g)[0] for g in np.unique(pi)]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(idx_groups), len(idx_groups))
        ii = np.concatenate([idx_groups[k] for k in pick])
        vals.append(auc(s[ii], y[ii]))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
