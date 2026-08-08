"""Offline evaluation of Stage 2 frozen trajectories (identity, floor, gating).

Run after generation:
  python evaluate_offline.py --traj ../data/stage2_qwen35_0.8b_gsm8k.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_core import (  # noqa: E402
    auroc,
    best_tau,
    delta_identity,
    dominance_gap,
    flip_components,
    floor_passes,
    gate_accuracy,
    implicit_operating_point,
    lambda_floor,
    roc_points,
    solve_delta_floor_auroc_star,
    sweep_tau,
    triggered_mask,
)


def load_traj(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", type=Path, required=True)
    ap.add_argument("--delta", type=float, default=0.01)
    ap.add_argument("--signal", default="p_norm", choices=["p_norm", "seq_ll", "conf_verb", "mean_logprob"])
    args = ap.parse_args()

    rows = load_traj(args.traj)
    y0 = np.array([r["y0"] for r in rows])
    yf = np.array([r["yf"] for r in rows])
    changed = np.array([r["changed"] for r in rows], dtype=bool)
    conf = np.array([r.get(args.signal, float("nan")) for r in rows], dtype=float)
    if np.any(np.isnan(conf)):
        med = float(np.nanmedian(conf))
        conf = np.where(np.isnan(conf), med, conf)

    print(f"n={len(rows)}  signal={args.signal}")
    print(f"acc0={y0.mean():.4f}  acc_always={yf.mean():.4f}  P(changed)={changed.mean():.4f}")

    always = flip_components(y0, yf, np.ones(len(y0), dtype=bool))
    r, d = always["r"], always["d"]
    # Prefer median-tau r/d for floor (more representative of selective regime)
    tau_med = float(np.median(conf))
    mid = flip_components(y0, yf, triggered_mask(conf, tau_med))
    r_hat, d_hat = mid["r"], mid["d"]
    if r_hat <= 0:
        r_hat = max(r, 1e-6)
    if d_hat <= 0:
        d_hat = max(d, 1e-6)

    lam = lambda_floor(float(y0.mean()), r_hat, d_hat)
    auc = auroc(conf, y0)
    star = solve_delta_floor_auroc_star(float(y0.mean()), r_hat, d_hat, delta=args.delta)
    print(f"ALWAYS: r={r:.3f} d={d:.3f} Delta={always['Delta']:.4f}")
    print(f"median-tau: r={r_hat:.3f} d={d_hat:.3f} lambda={lam:.3f}")
    print(f"AUROC={auc:.4f}  AUROC*={star}  floor_pass={floor_passes(auc, float(y0.mean()), r_hat, d_hat, args.delta)}")

    # Identity regression across tau grid
    sw = sweep_tau(y0, yf, conf, n_tau=41)
    max_err = 0.0
    for tau in sw["tau"]:
        comp = flip_components(y0, yf, triggered_mask(conf, tau))
        err = abs(comp["Delta"] - delta_identity(comp["acc0"], comp["TPR"], comp["FPR"], comp["r"], comp["d"]))
        max_err = max(max_err, err)
    print(f"identity max_err={max_err:.2e}")

    tau_star, d_star = best_tau(y0, yf, conf)
    acc_sel = gate_accuracy(y0, yf, conf, tau_star)
    acc_never, acc_always = float(y0.mean()), float(yf.mean())
    gain = acc_sel - max(acc_never, acc_always)
    print(f"best_tau Delta={d_star:.4f} acc_select={acc_sel:.4f} gain_vs_max={gain:.4f}")

    fpr_i, tpr_i = implicit_operating_point(y0, changed)
    fpr_c, tpr_c = roc_points(conf, y0)
    gap = dominance_gap(fpr_i, tpr_i, fpr_c, tpr_c)
    print(f"implicit (FPR,TPR)=({fpr_i:.3f},{tpr_i:.3f})  dominance_gap={gap:.3f}")

    # Gate summary for W1
    n_wrong = int((y0 == 0).sum())
    n_right = int((y0 == 1).sum())
    print(f"counts: wrong={n_wrong} right={n_right}  floor_gate_ok={0.20 <= acc_never <= 0.85 and n_wrong >= 60 and n_right >= 60}")
    print(f"rigidity_ok={0.03 <= changed.mean() <= 0.97}")


if __name__ == "__main__":
    main()
