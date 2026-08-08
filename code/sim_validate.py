"""Seven instrument checks for the calibration-floor registered report.

Run: python3 sim_validate.py
No GPU / no LLM required.
"""
from __future__ import annotations

import numpy as np

from cf_core import (
    auroc,
    best_tau,
    delta_identity,
    dominance_gap,
    flip_components,
    floor_passes,
    gate_accuracy,
    implicit_operating_point,
    lambda_floor,
    max_delta_binormal,
    roc_points,
    solve_delta_floor_auroc_star,
    sweep_tau,
    triggered_mask,
)
from sim_trajectory import make_cell_grid, make_trajectory


def check1_identity(n: int = 5000, seed: int = 7) -> dict:
    """Delta(tau) = helpful - harmful == identity formula at every tau."""
    traj = make_trajectory(n, acc0=0.52, r=0.48, d=0.75, auroc_target=0.78, seed=seed)
    sw = sweep_tau(traj["y0"], traj["yf"], traj["conf"], n_tau=81)
    max_err = 0.0
    for tau in sw["tau"]:
        trig = triggered_mask(traj["conf"], tau)
        comp = flip_components(traj["y0"], traj["yf"], trig)
        id_val = delta_identity(comp["acc0"], comp["TPR"], comp["FPR"], comp["r"], comp["d"])
        err = abs(comp["Delta"] - id_val)
        max_err = max(max_err, err)
    ok = max_err < 1e-12
    return {"max_err": max_err, "ok": ok}


def check2_always_endpoint() -> dict:
    """ALWAYS revise: profit iff lambda < 1."""
    cases = [
        (0.55, 0.50, 0.80),  # lambda > 1
        (0.55, 0.60, 0.30),  # lambda < 1
        (0.70, 0.40, 0.90),  # lambda >> 1 (Huang-like)
    ]
    results = []
    for acc0, r, d in cases:
        lam = lambda_floor(acc0, r, d)
        delta_always = (1 - acc0) * r - acc0 * d  # TPR=FPR=1
        pred = lam < 1
        actual = delta_always > 0
        results.append({"acc0": acc0, "r": r, "d": d, "lam": lam, "pred": pred, "actual": actual})
    ok = all(r["pred"] == r["actual"] for r in results)
    return {"cases": results, "ok": ok}


def check3_delta_floor() -> dict:
    """Binormal delta-floor: AUROC* separates pass/fail cells."""
    cells = make_cell_grid(seed=13)
    delta = 0.01
    preds, actuals = [], []
    for cell in cells:
        y0, yf, conf = cell["y0"], cell["yf"], cell["conf"]
        comp = flip_components(y0, yf, np.ones(len(y0), dtype=bool))  # ALWAYS
        r_hat = flip_components(y0, yf, triggered_mask(conf, np.median(conf)))["r"]
        d_hat = flip_components(y0, yf, triggered_mask(conf, np.median(conf)))["d"]
        auc = auroc(conf, y0)
        star = solve_delta_floor_auroc_star(cell["acc0"], cell["r"], cell["d"], delta=delta)
        pred = floor_passes(auc, cell["acc0"], cell["r"], cell["d"], delta=delta)
        _, max_delta = best_tau(y0, yf, conf)
        actual = max_delta >= delta
        preds.append(pred)
        actuals.append(actual)
    acc = float(np.mean(np.array(preds) == np.array(actuals)))
    ok = acc >= 0.8
    return {"agreement": acc, "preds": preds, "actuals": actuals, "ok": ok}


def check4_offline_vs_bruteforce(n: int = 3000, seed: int = 42) -> dict:
    """Offline gating accuracy matches per-sample brute force."""
    traj = make_trajectory(n, 0.48, 0.52, 0.70, 0.80, seed=seed)
    tau, _ = best_tau(traj["y0"], traj["yf"], traj["conf"])
    offline = gate_accuracy(traj["y0"], traj["yf"], traj["conf"], tau)
    trig = triggered_mask(traj["conf"], tau)
    brute = float(np.mean(np.where(trig, traj["yf"], traj["y0"])))
    err = abs(offline - brute)
    ok = err < 1e-15
    return {"offline": offline, "brute": brute, "err": err, "ok": ok}


def check5_explicit_dominates_implicit(seed: int = 99) -> dict:
    """Explicit ROC above implicit point; gap correlates with gating gain."""
    cells = make_cell_grid(seed=seed)
    gaps, gains = [], []
    for cell in cells:
        y0, yf, conf, changed = cell["y0"], cell["yf"], cell["conf"], cell["changed"]
        fpr_c, tpr_c = roc_points(conf, y0)
        fpr_i, s_i = implicit_operating_point(y0, changed)
        gap = dominance_gap(fpr_i, s_i, fpr_c, tpr_c)
        acc_never = float(y0.mean())
        acc_always = float(yf.mean())
        tau, _ = best_tau(y0, yf, conf)
        acc_sel = gate_accuracy(y0, yf, conf, tau)
        gain = acc_sel - max(acc_never, acc_always)
        gaps.append(gap)
        gains.append(gain)
    gaps = np.array(gaps)
    gains = np.array(gains)
    frac_pos = float(np.mean(gaps > 0))
    if len(gaps) > 2 and np.std(gaps) > 0 and np.std(gains) > 0:
        rho = float(np.corrcoef(gaps, gains)[0, 1])
    else:
        rho = float("nan")
    ok = frac_pos >= 0.8 and (np.isnan(rho) or rho > 0.5)
    return {"frac_gap_pos": frac_pos, "gap_gain_rho": rho, "ok": ok}


def check6_degenerate_corner() -> dict:
    """AUROC > 0.5 alone is insufficient: max Delta can be < delta at high AUROC if lambda is high."""
    acc0, r, d = 0.74, 0.28, 0.96
    lam = lambda_floor(acc0, r, d)
    mu_hi = 1.2
    max_d = max_delta_binormal(mu_hi, acc0, r, d)
    auroc_hi = float(__import__("scipy.stats", fromlist=["norm"]).norm.cdf(mu_hi / np.sqrt(2)))
    ok = auroc_hi > 0.5 and max_d < 0.01 and lam > 1
    return {"lam": lam, "auroc_hi": auroc_hi, "max_delta": max_d, "ok": ok}


def _brute_force_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """O(n_pos * n_neg) pairwise-comparison AUROC (ties credited 0.5), used
    only as an independent reference for check7 -- does not share any code
    path with cf_core.auroc's rank-based implementation."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = 0.0
    for p in pos:
        wins += np.sum(neg < p) + 0.5 * np.sum(neg == p)
    return float(wins / (len(pos) * len(neg)))


def _brute_force_roc(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Explicit per-unique-threshold ROC: recomputes TP/FP from scratch at
    every distinct score value, independent of roc_points' incremental
    tie-group-stepping implementation."""
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    thresholds = np.unique(scores)[::-1]
    fprs, tprs = [0.0], [0.0]
    for thr in thresholds:
        pred_pos = scores >= thr
        tp = int(np.sum(pred_pos & (labels == 1)))
        fp = int(np.sum(pred_pos & (labels == 0)))
        fprs.append(fp / n_neg)
        tprs.append(tp / n_pos)
    return np.array(fprs), np.array(tprs)


def check7_roc_auroc_correctness(seed: int = 123) -> dict:
    """Regression test for the 2026-07-26 coauthor-review fix: roc_points/auroc
    must agree with an independent brute-force reference on (a) continuous
    no-tie scores, (b) heavily-tied discrete scores (the verbalized-confidence
    signal's actual shape), and (c) a fully degenerate all-tied score array.
    Guards against the pre-fix bug where roc_points silently collapsed to
    (0,0)->(1,1) (stable mergesort ascending + descending threshold walk from
    the wrong end) and auroc broke ties by sort order instead of averaging
    them (biasing AUROC down whenever the signal has ties)."""
    rng = np.random.default_rng(seed)
    cases: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    labels_a = np.array([0] * 60 + [1] * 60)
    scores_a = np.concatenate([rng.normal(0, 1, 60), rng.normal(1.2, 1, 60)])
    cases["continuous_no_ties"] = (scores_a, labels_a)

    conf_b = rng.choice([0, 50, 60, 70, 80, 90, 100], 300,
                         p=[.05, .1, .15, .2, .2, .2, .1]).astype(float)
    labels_b = (rng.random(300) < (conf_b / 130 + 0.15)).astype(int)
    cases["heavy_ties"] = (conf_b, labels_b)

    scores_c = np.ones(40)
    labels_c = np.array([1] * 20 + [0] * 20)
    cases["all_tied_degenerate"] = (scores_c, labels_c)

    def trap_area(x: np.ndarray, y: np.ndarray) -> float:
        return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))

    results = {}
    ok = True
    for name, (scores, labels) in cases.items():
        auc_ref = _brute_force_auroc(scores, labels)
        auc_got = auroc(scores, labels)
        fpr_ref, tpr_ref = _brute_force_roc(scores, labels)
        fpr_got, tpr_got = roc_points(scores, labels)
        area_ref = trap_area(fpr_ref, tpr_ref)
        area_got = trap_area(fpr_got, tpr_got)
        n_interior = int(np.sum((fpr_got > 0) & (fpr_got < 1)))
        results[name] = {
            "auc_ref": round(auc_ref, 6), "auc_got": round(auc_got, 6),
            "roc_area_ref": round(area_ref, 6), "roc_area_got": round(area_got, 6),
            "n_interior_fpr_points": n_interior,
        }
        if abs(auc_ref - auc_got) > 1e-9 or abs(area_ref - area_got) > 1e-9:
            ok = False

    if results["continuous_no_ties"]["n_interior_fpr_points"] == 0:
        ok = False
    if results["heavy_ties"]["n_interior_fpr_points"] == 0:
        ok = False
    return {"cases": results, "ok": ok}


def main() -> None:
    checks = [
        ("Check 1: per-tau identity", check1_identity()),
        ("Check 2: ALWAYS endpoint (lambda < 1)", check2_always_endpoint()),
        ("Check 3: delta-floor prediction", check3_delta_floor()),
        ("Check 4: offline gating = brute force", check4_offline_vs_bruteforce()),
        ("Check 5: explicit dominates implicit", check5_explicit_dominates_implicit()),
        ("Check 6: delta correction (degenerate corner)", check6_degenerate_corner()),
        ("Check 7: roc_points/auroc vs. brute-force reference", check7_roc_auroc_correctness()),
    ]
    print("Calibration-floor instrument validation")
    print("=" * 50)
    all_ok = True
    for name, res in checks:
        status = "PASS" if res["ok"] else "FAIL"
        print(f"{status}  {name}")
        for k, v in res.items():
            if k != "ok":
                print(f"       {k}: {v}")
        all_ok &= res["ok"]
    print("=" * 50)
    print("ALL PASS" if all_ok else "SOME CHECKS FAILED")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
