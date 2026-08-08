"""Floor analysis redo (2026-07-20), addressing reviewer critique that a
single AUROC number under a binormal-ROC assumption can't determine
achievable utility on its own (different ROC shapes, same AUROC, can have
different max Delta), and that the binormal assumption itself was never
checked against the empirical ROC.

For each floor cell (content margin, dev split):
  1. ROC utility frontier: the full empirical Delta(tau) curve via direct
     threshold sweep (no binormal assumption) -- not just its max.
  2. Nonparametric bootstrap floor: percentile CI (B=10^4) on max_tau
     Delta(tau), giving a floor_pass call that doesn't route through
     AUROC* at all.
  3. Binormal goodness-of-fit: fit mu to match the empirical AUROC, then
     compare the binormal-predicted TPR(FPR) curve to the empirical ROC
     points at the same FPR grid (max abs deviation + R^2). Flags cells
     where the binormal assumption underlying the paper's headline
     AUROC*/lambda numbers is a poor description of the actual signal.

Output: printed table + data/floor_redo.json.

Usage:
  uv run --with numpy --with scipy python floor_redo.py [--fast]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_core import (  # noqa: E402
    PLACEHOLDER_STRINGS,
    auroc,
    auroc_from_mu,
    mu_from_auroc,
    roc_points,
    solve_delta_floor_auroc_star,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
HOLDOUT_DIR = DATA_DIR / "holdout"
FLOOR_CELLS = ["qwen35_0.8b_arc", "qwen35_0.8b_gsm8k", "qwen35_0.8b_mmlu",
               "qwen35_2b_arc", "qwen35_2b_gsm8k", "qwen35_2b_mmlu"]
SIGNALS = ("p_norm", "p_true", "conf_verb", "a_softmax", "seq_ll")
DELTA = 0.01
B_MAIN = 10_000


def is_bad(ans) -> bool:
    return ans is None or (isinstance(ans, str) and any(p in ans for p in PLACEHOLDER_STRINGS))


def load_content_rows(name: str) -> list[dict]:
    dev = HOLDOUT_DIR / f"{name}.dev.jsonl"
    rows = [json.loads(l) for l in dev.open() if l.strip()]
    return [r for r in rows if not is_bad(r.get("a0_answer")) and not is_bad(r.get("yf_answer"))]


def best_signal(rows: list[dict]) -> tuple[str | None, float]:
    y0 = np.array([r["y0"] for r in rows])
    best, best_auc = None, float("nan")
    for sig in SIGNALS:
        v = np.array([r.get(sig, float("nan")) or float("nan") for r in rows], dtype=float)
        m = ~np.isnan(v)
        if m.sum() < 30 or len(set(y0[m])) < 2:
            continue
        a = auroc(-v[m], 1 - y0[m])
        if np.isnan(best_auc) or a > best_auc:
            best, best_auc = sig, a
    return best, float(best_auc)


def delta_at_tau(y0: np.ndarray, yf: np.ndarray, conf: np.ndarray, tau: float) -> float:
    trig = conf < tau  # gate rule: revise iff confidence < tau
    n = len(y0)
    return float(((trig & (y0 == 0) & (yf == 1)).sum() - (trig & (y0 == 1) & (yf == 0)).sum()) / n)


def utility_frontier(y0: np.ndarray, yf: np.ndarray, conf: np.ndarray, n_tau: int = 101) -> dict:
    taus = np.unique(np.quantile(conf, np.linspace(0, 1, n_tau)))
    deltas = np.array([delta_at_tau(y0, yf, conf, t) for t in taus])
    return {"tau": taus, "delta": deltas, "max_delta": float(deltas.max()), "argmax_tau": float(taus[np.argmax(deltas)])}


def bootstrap_max_delta(y0, yf, conf, B: int, rng: np.random.Generator) -> dict:
    n = len(y0)
    idx = rng.integers(0, n, size=(B, n))
    taus = np.unique(np.quantile(conf, np.linspace(0, 1, 41)))  # coarser grid for speed
    boot_max = np.empty(B)
    for b in range(B):
        y0b, yfb, cb = y0[idx[b]], yf[idx[b]], conf[idx[b]]
        best = 0.0
        for t in taus:
            trig = cb < t
            d = ((trig & (y0b == 0) & (yfb == 1)).sum() - (trig & (y0b == 1) & (yfb == 0)).sum()) / n
            best = max(best, d)
        boot_max[b] = best
    return {"ci": [float(np.percentile(boot_max, 2.5)), float(np.percentile(boot_max, 97.5))],
            "mean": float(boot_max.mean())}


def binormal_goodness_of_fit(scores: np.ndarray, labels: np.ndarray, empirical_auroc: float) -> dict:
    """labels: 1 = positive class for ROC purposes (here: y0==0, i.e. 'wrong').
    scores: higher = more predicted-wrong (so ROC is over detecting wrong answers)."""
    fpr_emp, tpr_emp = roc_points(scores, labels)
    mu = mu_from_auroc(empirical_auroc)
    fpr_grid = np.clip(fpr_emp, 1e-4, 1 - 1e-4)
    tpr_pred = sps.norm.cdf(mu + sps.norm.ppf(fpr_grid))
    resid = tpr_emp - tpr_pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((tpr_emp - tpr_emp.mean()) ** 2)) or 1e-9
    r2 = 1 - ss_res / ss_tot
    return {"max_abs_dev": float(np.max(np.abs(resid))), "r2": float(r2), "mu_fit": float(mu)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="B=1000 for a quick pass")
    args = ap.parse_args()
    B = 1000 if args.fast else B_MAIN
    rng = np.random.default_rng(2026)

    out = {}
    print(f"{'cell':<20} {'sig':>9} {'AUROC':>6} {'AUROC*(bin)':>11} {'bin_pass':>8} | "
          f"{'max_D(emp)':>10} {'boot CI':>18} {'np_pass':>7} | {'binormal R2':>11} {'max|dev|':>8}")
    for name in FLOOR_CELLS:
        rows = load_content_rows(name)
        if len(rows) < 40:
            print(f"[skip, n={len(rows)}] {name}")
            continue
        sig, auc = best_signal(rows)
        if sig is None:
            print(f"[skip, no signal] {name}")
            continue
        y0 = np.array([r["y0"] for r in rows])
        yf = np.array([r["yf"] for r in rows])
        conf = np.array([float(r[sig]) for r in rows])

        acc0 = float(y0.mean())
        n_trig_wrong_ref = int(((y0 == 0)).sum())
        # r, d at the frontier's own argmax tau, for the binormal AUROC* comparison
        front = utility_frontier(y0, yf, conf)
        tau_star = front["argmax_tau"]
        trig = conf < tau_star
        n_wrong, n_right = int((y0 == 0).sum()), int((y0 == 1).sum())
        r_hat = float((trig & (y0 == 0) & (yf == 1)).sum() / max((trig & (y0 == 0)).sum(), 1))
        d_hat = float((trig & (y0 == 1) & (yf == 0)).sum() / max((trig & (y0 == 1)).sum(), 1))
        star = solve_delta_floor_auroc_star(acc0, max(r_hat, 1e-6), max(d_hat, 1e-6), delta=DELTA)
        bin_pass = bool(not np.isnan(star) and auc > star)

        boot = bootstrap_max_delta(y0, yf, conf, B, rng)
        np_pass = bool(boot["ci"][0] >= DELTA)  # conservative: even the CI lower bound clears delta

        gof = binormal_goodness_of_fit(-conf, 1 - y0, auc)

        out[name] = {"signal": sig, "auroc": auc, "auroc_star": float(star), "binormal_pass": bin_pass,
                     "empirical_max_delta": front["max_delta"], "bootstrap_ci": boot["ci"],
                     "nonparametric_pass": np_pass, "binormal_r2": gof["r2"], "binormal_max_dev": gof["max_abs_dev"]}
        star_s = f"{star:.3f}" if not np.isnan(star) else "n/a"
        print(f"{name.replace('qwen35_',''):<20} {sig:>9} {auc:>6.3f} {star_s:>11} {'PASS' if bin_pass else 'fail':>8} | "
              f"{front['max_delta']:>+10.3f} [{boot['ci'][0]:+.3f},{boot['ci'][1]:+.3f}] "
              f"{'PASS' if np_pass else 'fail':>7} | {gof['r2']:>11.3f} {gof['max_abs_dev']:>8.3f}")

    (DATA_DIR / "floor_redo.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {DATA_DIR / 'floor_redo.json'}")


if __name__ == "__main__":
    main()
