"""Synthetic always-revise trajectories with known (acc0, r, d, AUROC) parameters.

Used to validate the calibration-floor instrument before any LLM data collection.
"""
from __future__ import annotations

import numpy as np


def make_trajectory(
    n: int,
    acc0: float,
    r: float,
    d: float,
    auroc_target: float,
    dominance_frac: float = 0.55,
    seed: int = 0,
) -> dict:
    """Build a frozen always-revise trajectory with controllable geometry.

    Confidence ranks higher on correct answers (target AUROC). Revision outcomes
    follow constant r/d. The implicit keep/change decision is a *suboptimal*
    flip policy calibrated to sit below the explicit ROC at a reference FPR.
    """
    rng = np.random.default_rng(seed)
    y0 = (rng.random(n) < acc0).astype(int)
    yf = y0.copy()

    mu = np.sqrt(2) * _norm_ppf(auroc_target)
    z = rng.standard_normal(n)
    latent = mu * (2 * y0 - 1) + np.sqrt(max(1 - mu**2, 1e-9)) * z
    conf = _rank_to_unit(latent)

    wrong_idx = np.where(y0 == 0)[0]
    right_idx = np.where(y0 == 1)[0]
    rng.shuffle(wrong_idx)
    rng.shuffle(right_idx)

    n_fix = int(round(r * len(wrong_idx)))
    n_break = int(round(d * len(right_idx)))
    fix_set = set(wrong_idx[:n_fix])
    break_set = set(right_idx[:n_break])

    for i in range(n):
        if i in fix_set:
            yf[i] = 1
        elif i in break_set:
            yf[i] = 0

    # Implicit flips: target a dominated operating point below the explicit ROC.
    from cf_core import roc_points, tpr_at_fpr

    fpr_c, tpr_c = roc_points(conf, y0)
    fpr_ref = 0.35
    tpr_ref = tpr_at_fpr(fpr_ref, fpr_c, tpr_c)
    target_fpr = fpr_ref
    target_tpr = max(0.05, dominance_frac * tpr_ref)

    changed = np.zeros(n, dtype=bool)
    if len(right_idx):
        n_flip_right = int(round(target_fpr * len(right_idx)))
        flip_right = right_idx[np.argsort(conf[right_idx])[:n_flip_right]]
        changed[flip_right] = True
    if len(wrong_idx):
        n_flip_wrong = int(round(target_tpr * len(wrong_idx)))
        flip_wrong = wrong_idx[np.argsort(conf[wrong_idx])[:n_flip_wrong]]
        changed[flip_wrong] = True

    return {
        "y0": y0,
        "yf": yf,
        "conf": conf,
        "changed": changed,
        "acc0": float(y0.mean()),
        "r": r,
        "d": d,
        "auroc_target": auroc_target,
    }


def make_cell_grid(seed: int = 0) -> list[dict]:
    """A small grid of (acc0, r, d, auroc) cells for validation."""
    specs = [
        (0.55, 0.45, 0.85, 0.72, 0.50),
        (0.55, 0.55, 0.85, 0.82, 0.45),
        (0.55, 0.45, 0.30, 0.65, 0.55),
        (0.70, 0.35, 0.90, 0.68, 0.60),
        (0.40, 0.60, 0.80, 0.78, 0.40),
    ]
    cells = []
    for i, (acc0, r, d, auc, dom) in enumerate(specs):
        traj = make_trajectory(2000, acc0, r, d, auc, dominance_frac=dom, seed=seed + i)
        traj["cell_id"] = i
        cells.append(traj)
    return cells


def _norm_ppf(p: float) -> float:
    from scipy.stats import norm
    return float(norm.ppf(np.clip(p, 1e-6, 1 - 1e-6)))


def _rank_to_unit(x: np.ndarray) -> np.ndarray:
    ranks = np.argsort(np.argsort(x)) + 1
    return ranks / (len(x) + 1)
