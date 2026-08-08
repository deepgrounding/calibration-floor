"""Calibration-floor core math: per-sample identity, gating, floor criterion.

Implements the exact per-threshold gain identity
  Delta(tau) = (1-acc0)*TPR(tau)*r(tau) - acc0*FPR(tau)*d(tau),
the lambda-floor profitability condition, binormal delta-floor AUROC*,
offline selective-gating evaluation on frozen always-revise trajectories,
and the explicit-vs-implicit discrimination gap (H2m).

Pure NumPy/SciPy; no LLM calls. Reference implementation for sim_validate.py.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm, rankdata


# ----------------------------------------------------------------------
# Per-threshold decomposition (identity)
# ----------------------------------------------------------------------

def triggered_mask(conf: np.ndarray, tau: float, higher_is_confident: bool = True) -> np.ndarray:
    """Gate fires (sample is sent to revision) when confidence is LOW."""
    if higher_is_confident:
        return conf < tau
    return conf > tau


def flip_components(
    y0: np.ndarray,
    yf: np.ndarray,
    trig: np.ndarray,
) -> dict[str, float]:
    """helpful, harmful, r, d, TPR, FPR for a boolean trigger mask."""
    n = len(y0)
    wrong = y0 == 0
    right = y0 == 1
    acc0 = float(y0.mean())

    helpful = float(np.mean(trig & wrong & (yf == 1))) if n else 0.0
    harmful = float(np.mean(trig & right & (yf == 0))) if n else 0.0

    n_trig_wrong = int(np.sum(trig & wrong))
    n_trig_right = int(np.sum(trig & right))
    n_wrong = int(np.sum(wrong))
    n_right = int(np.sum(right))

    tpr = float(n_trig_wrong / n_wrong) if n_wrong else 0.0
    fpr = float(n_trig_right / n_right) if n_right else 0.0
    r = float(np.sum(trig & wrong & (yf == 1)) / n_trig_wrong) if n_trig_wrong else 0.0
    d = float(np.sum(trig & right & (yf == 0)) / n_trig_right) if n_trig_right else 0.0

    return {
        "acc0": acc0,
        "helpful": helpful,
        "harmful": harmful,
        "Delta": helpful - harmful,
        "TPR": tpr,
        "FPR": fpr,
        "r": r,
        "d": d,
    }


def delta_identity(acc0: float, tpr: float, fpr: float, r: float, d: float) -> float:
    return (1 - acc0) * tpr * r - acc0 * fpr * d


def lambda_floor(acc0: float, r: float, d: float) -> float:
    """Slope of the profitability ray: TPR/FPR must exceed this."""
    denom = (1 - acc0) * r
    if denom <= 0:
        return float("inf")
    return acc0 * d / denom


def profit_condition(tpr: float, fpr: float, lam: float) -> bool:
    if fpr <= 0:
        return tpr > 0 and lam < float("inf")
    return tpr / fpr > lam


# ----------------------------------------------------------------------
# Binormal ROC and delta-floor AUROC*
# ----------------------------------------------------------------------

def binormal_tpr(fpr: np.ndarray | float, mu: float) -> np.ndarray | float:
    """Equal-variance binormal ROC: TPR = Phi(mu + Phi^{-1}(FPR))."""
    fpr = np.asarray(fpr, dtype=float)
    fpr = np.clip(fpr, 1e-9, 1 - 1e-9)
    return norm.cdf(mu + norm.ppf(fpr))


def max_delta_binormal(mu: float, acc0: float, r: float, d: float, n_grid: int = 5001) -> float:
    """Max Delta(tau) over tau under binormal ROC with latent separation mu."""
    fpr = np.linspace(0, 1, n_grid)
    tpr = binormal_tpr(fpr, mu)
    delta = (1 - acc0) * tpr * r - acc0 * fpr * d
    return float(np.max(delta))


def auroc_from_mu(mu: float) -> float:
    return float(norm.cdf(mu / np.sqrt(2)))


def mu_from_auroc(auroc: float) -> float:
    auroc = float(np.clip(auroc, 1e-6, 1 - 1e-6))
    return float(norm.ppf(auroc) * np.sqrt(2))


def solve_delta_floor_auroc_star(
    acc0: float,
    r: float,
    d: float,
    delta: float = 0.01,
    mu_lo: float = -4.0,
    mu_hi: float = 4.0,
    tol: float = 1e-4,
) -> float:
    """Minimum binormal AUROC* such that max_tau Delta(tau) >= delta."""
    d0 = max_delta_binormal(mu_lo, acc0, r, d)
    if d0 >= delta:
        return auroc_from_mu(mu_lo)
    d1 = max_delta_binormal(mu_hi, acc0, r, d)
    if d1 < delta:
        return float("nan")  # unreachable at any finite discrimination

    lo, hi = mu_lo, mu_hi
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if max_delta_binormal(mid, acc0, r, d) >= delta:
            hi = mid
        else:
            lo = mid
    return auroc_from_mu(hi)


def floor_passes(
    auroc: float,
    acc0: float,
    r: float,
    d: float,
    delta: float = 0.01,
) -> bool:
    star = solve_delta_floor_auroc_star(acc0, r, d, delta=delta)
    if np.isnan(star):
        return False
    return auroc > star


# ----------------------------------------------------------------------
# ROC from scores (rank-based)
# ----------------------------------------------------------------------

def roc_points(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (FPR, TPR) curve points from confidence scores and binary labels (1=correct).

    Threshold sweeps tau from +inf down to -inf; a sample counts as "positive"
    (predicted correct) once score >= tau. Walk scores in descending order,
    admitting each tied-score group in one step (a tie group must move onto
    the curve together, not be split across two "thresholds" that don't
    exist in the data) so the curve is the standard empirical ROC staircase
    rather than degenerating to (0,0)->(1,1).
    """
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos == 0 or n_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])

    order = np.argsort(-scores, kind="mergesort")  # descending, stable
    s = scores[order]
    y = labels[order]

    fprs, tprs = [0.0], [0.0]
    tp = fp = 0
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j < n and s[j] == s[i]:
            j += 1
        tp += int(np.sum(y[i:j] == 1))
        fp += int(np.sum(y[i:j] == 0))
        fprs.append(fp / n_neg)
        tprs.append(tp / n_pos)
        i = j
    return np.array(fprs), np.array(tprs)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUROC using average (mid-)ranks, so tied scores contribute
    0.5 rather than being silently broken by sort order (see amendment log,
    2026-07-26 coauthor-review fix)."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([pos, neg]))  # average rank within ties
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def tpr_at_fpr(fpr_target: float, fpr_curve: np.ndarray, tpr_curve: np.ndarray) -> float:
    return float(np.interp(fpr_target, fpr_curve, tpr_curve))


# ----------------------------------------------------------------------
# Offline gating on frozen trajectories
# ----------------------------------------------------------------------

def gate_accuracy(y0: np.ndarray, yf: np.ndarray, conf: np.ndarray, tau: float) -> float:
    trig = triggered_mask(conf, tau)
    y_out = np.where(trig, yf, y0)
    return float(y_out.mean())


def sweep_tau(
    y0: np.ndarray,
    yf: np.ndarray,
    conf: np.ndarray,
    n_tau: int = 101,
) -> dict[str, np.ndarray]:
    """Grid over confidence quantile thresholds."""
    taus = np.quantile(conf, np.linspace(0, 1, n_tau))
    taus = np.unique(taus)
    deltas = np.empty(len(taus))
    accs = np.empty(len(taus))
    for i, tau in enumerate(taus):
        comp = flip_components(y0, yf, triggered_mask(conf, tau))
        deltas[i] = comp["Delta"]
        accs[i] = gate_accuracy(y0, yf, conf, tau)
    return {"tau": taus, "Delta": deltas, "acc": accs}


def best_tau(
    y0: np.ndarray,
    yf: np.ndarray,
    conf: np.ndarray,
    n_tau: int = 101,
) -> tuple[float, float]:
    sw = sweep_tau(y0, yf, conf, n_tau=n_tau)
    idx = int(np.argmax(sw["Delta"]))
    return float(sw["tau"][idx]), float(sw["Delta"][idx])


# ----------------------------------------------------------------------
# Implicit vs explicit (H2m)
# ----------------------------------------------------------------------

def implicit_operating_point(y0: np.ndarray, changed: np.ndarray) -> tuple[float, float]:
    """(FPR_implicit, TPR_implicit) from always-revise flip decisions."""
    wrong = y0 == 0
    right = y0 == 1
    s = float(np.mean(changed[wrong])) if np.any(wrong) else 0.0
    fpr_imp = float(np.mean(changed[right])) if np.any(right) else 0.0
    return fpr_imp, s


def dominance_gap(
    fpr_imp: float,
    s_imp: float,
    fpr_curve: np.ndarray,
    tpr_curve: np.ndarray,
) -> float:
    """TPR_explicit(FPR=fpr_imp) - s_imp."""
    tpr_exp = tpr_at_fpr(fpr_imp, fpr_curve, tpr_curve)
    return float(tpr_exp - s_imp)


# ----------------------------------------------------------------------
# P2 offline suite: oracle regret, random-gate baseline, r/d CV switch
# ----------------------------------------------------------------------

def oracle_acc(y0: np.ndarray, yf: np.ndarray) -> float:
    """Per-sample oracle: correct if EITHER the original or revised answer is correct."""
    return float(np.mean(np.maximum(y0, yf)))


def oracle_regret(y0: np.ndarray, yf: np.ndarray, conf: np.ndarray, tau: float) -> dict[str, float]:
    """Regret of the selective gate vs. the per-sample oracle, normalized per
    ANALYSIS_PLAN_OPT3.md H2 target: regret / (acc_oracle - max(NEVER,ALWAYS)) < 0.50.
    """
    acc_oracle = oracle_acc(y0, yf)
    acc_sel = gate_accuracy(y0, yf, conf, tau)
    acc_never, acc_always = float(y0.mean()), float(yf.mean())
    denom = acc_oracle - max(acc_never, acc_always)
    regret = acc_oracle - acc_sel
    frac = float(regret / denom) if denom > 1e-9 else float("nan")
    return {
        "acc_oracle": acc_oracle,
        "acc_select": acc_sel,
        "regret": regret,
        "regret_frac": frac,
        "pass_h2_target": bool(frac < 0.50) if not np.isnan(frac) else False,
    }


def random_gate_baseline(
    y0: np.ndarray,
    yf: np.ndarray,
    trigger_rate: float,
    n_boot: int = 10000,
    seed: int = 7,
) -> dict[str, float]:
    """Matched-rate null: fire the gate on a uniformly random subset of the same
    size as the selective gate's trigger set, repeated n_boot times.
    """
    rng = np.random.default_rng(seed)
    n = len(y0)
    k = int(round(trigger_rate * n))
    accs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.choice(n, size=k, replace=False)
        trig = np.zeros(n, dtype=bool)
        trig[idx] = True
        y_out = np.where(trig, yf, y0)
        accs[b] = y_out.mean()
    return {
        "trigger_rate": trigger_rate,
        "mean_acc": float(accs.mean()),
        "std_acc": float(accs.std()),
        "p95_acc": float(np.quantile(accs, 0.95)),
    }


def cv_r_d_over_tau(
    y0: np.ndarray,
    yf: np.ndarray,
    conf: np.ndarray,
    n_tau: int = 41,
) -> dict[str, float]:
    """Coefficient of variation of r(tau), d(tau) across the confidence-quantile
    grid. Per ANALYSIS_PLAN_OPT3.md: if CV(r) or CV(d) > 0.3, H1 must use the
    fully tau-resolved exact identity rather than a single constant-r/d floor
    (i.e. the median-tau r_hat/d_hat shortcut in evaluate_offline.py is invalid).
    """
    taus = np.quantile(conf, np.linspace(0.05, 0.95, n_tau))
    taus = np.unique(taus)
    rs, ds = [], []
    for tau in taus:
        comp = flip_components(y0, yf, triggered_mask(conf, tau))
        if comp["r"] > 0:
            rs.append(comp["r"])
        if comp["d"] > 0:
            ds.append(comp["d"])
    rs, ds = np.array(rs), np.array(ds)
    cv_r = float(rs.std() / rs.mean()) if len(rs) and rs.mean() > 0 else float("nan")
    cv_d = float(ds.std() / ds.mean()) if len(ds) and ds.mean() > 0 else float("nan")
    return {
        "cv_r": cv_r,
        "cv_d": cv_d,
        "n_tau_valid_r": int(len(rs)),
        "n_tau_valid_d": int(len(ds)),
        "use_constant_rd_floor": bool(
            (not np.isnan(cv_r) and cv_r <= 0.3) and (not np.isnan(cv_d) and cv_d <= 0.3)
        ),
    }


def loo_floor_predict(cells: list[dict]) -> dict:
    """Leave-one-out check of the floor criterion vs. two trivial baselines,
    per H1: 'LOO MAE of max Delta beats majority + acc0-only baselines'.

    Each cell dict needs: auroc, acc0, r, d, delta, max_delta_actual
    (the empirical best_tau Delta observed on that cell).
    n is typically small (< 30) until the primary grid is filled; this is the
    plumbing, not a powered test, until then.
    """
    n = len(cells)
    if n < 2:
        return {"n_cells": n, "note": "need >=2 cells for LOO"}

    floor_err, majority_err, acc0_err = [], [], []
    actual = np.array([c["max_delta_actual"] for c in cells])
    majority_pred = float(np.median(actual))  # trivial constant predictor (LOO-stable)

    for i, held_out in enumerate(cells):
        star = solve_delta_floor_auroc_star(
            held_out["acc0"], held_out["r"], held_out["d"], delta=held_out.get("delta", 0.01)
        )
        if np.isnan(star):
            floor_pred = 0.0
        else:
            # floor criterion's own point prediction: max_delta_binormal at this cell's AUROC
            mu = mu_from_auroc(held_out["auroc"])
            floor_pred = max_delta_binormal(mu, held_out["acc0"], held_out["r"], held_out["d"])
        floor_err.append(abs(floor_pred - held_out["max_delta_actual"]))
        majority_err.append(abs(majority_pred - held_out["max_delta_actual"]))
        # acc0-only baseline: linear fit of max_delta ~ acc0 on the other n-1 cells
        others = [c for j, c in enumerate(cells) if j != i]
        a0 = np.array([c["acc0"] for c in others])
        md = np.array([c["max_delta_actual"] for c in others])
        if len(others) >= 2 and np.std(a0) > 1e-9:
            slope, intercept = np.polyfit(a0, md, 1)
            acc0_pred = slope * held_out["acc0"] + intercept
        else:
            acc0_pred = float(np.mean(md)) if len(others) else 0.0
        acc0_err.append(abs(acc0_pred - held_out["max_delta_actual"]))

    return {
        "n_cells": n,
        "floor_mae": float(np.mean(floor_err)),
        "majority_mae": float(np.mean(majority_err)),
        "acc0_only_mae": float(np.mean(acc0_err)),
        "floor_beats_majority": bool(np.mean(floor_err) < np.mean(majority_err)),
        "floor_beats_acc0_only": bool(np.mean(floor_err) < np.mean(acc0_err)),
    }


# ----------------------------------------------------------------------
# Extraction/completion admission gate (added 2026-07-16)
#
# Discovered post-hoc: a meaningful fraction of trajectories have
# a0_answer/yf_answer == None (generation truncated at max_tokens before an
# explicit answer marker appeared) or a literal echoed placeholder instead of
# a substituted answer. Both are extraction failures, not measurements of
# reasoning/self-correction, and silently count as "wrong" in accuracy and
# identity computations -- inflating apparent harm from revision and
# corrupting acc0 itself when a0 is affected. This gate flags cells where
# that failure rate is too high to trust at face value, mirroring the
# existing floor/rigidity/signal admission gates in ANALYSIS_PLAN_OPT3.md.
# ----------------------------------------------------------------------

PLACEHOLDER_STRINGS = ("<answer>", "<letter>", "<number>")


def extraction_completeness(rows: list[dict]) -> dict[str, float]:
    """Fraction of a0/yf answers that are None (truncated before any marker)
    or a literal echoed placeholder token rather than a substituted answer."""
    n = len(rows)
    if n == 0:
        return {"n": 0, "frac_a0_bad": float("nan"), "frac_yf_bad": float("nan")}

    def is_bad(ans) -> bool:
        if ans is None:
            return True
        if isinstance(ans, str) and any(p in ans for p in PLACEHOLDER_STRINGS):
            return True
        return False

    frac_a0_bad = sum(1 for r in rows if is_bad(r.get("a0_answer"))) / n
    frac_yf_bad = sum(1 for r in rows if is_bad(r.get("yf_answer"))) / n
    return {"n": n, "frac_a0_bad": frac_a0_bad, "frac_yf_bad": frac_yf_bad}


def extraction_gate_passes(diag: dict[str, float], threshold: float = 0.25) -> bool:
    """Pass iff both a0 and yf extraction-failure rates are below threshold."""
    if diag["n"] == 0:
        return False
    return diag["frac_a0_bad"] < threshold and diag["frac_yf_bad"] < threshold
