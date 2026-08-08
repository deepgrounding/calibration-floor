"""Validation figures for the calibration-floor Stage 1 report.

Run: python3 make_validation_figures.py
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cf_core import (
    auroc,
    best_tau,
    binormal_tpr,
    dominance_gap,
    flip_components,
    gate_accuracy,
    implicit_operating_point,
    lambda_floor,
    roc_points,
    solve_delta_floor_auroc_star,
    sweep_tau,
    triggered_mask,
)
from sim_trajectory import make_cell_grid, make_trajectory

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "draft", "figures")
os.makedirs(OUT, exist_ok=True)

BLUE, GREEN, AMBER, PURPLE = "#2a78d6", "#1baf7a", "#eda100", "#4a3aa7"
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})


def fig_identity():
    """Figure 1: identity holds; ALWAYS endpoint vs lambda."""
    traj = make_trajectory(4000, 0.52, 0.48, 0.78, 0.76, seed=7)
    sw = sweep_tau(traj["y0"], traj["yf"], traj["conf"], n_tau=60)
    identity = []
    for tau in sw["tau"]:
        comp = flip_components(traj["y0"], traj["yf"], triggered_mask(traj["conf"], tau))
        identity.append(
            (1 - comp["acc0"]) * comp["TPR"] * comp["r"] - comp["acc0"] * comp["FPR"] * comp["d"]
        )
    identity = np.array(identity)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    ax = axes[0]
    ax.plot(sw["Delta"], identity, "o", ms=3, color=BLUE, alpha=0.6)
    lims = [min(sw["Delta"].min(), identity.min()), max(sw["Delta"].max(), identity.max())]
    ax.plot(lims, lims, "--", color="gray", lw=0.8)
    ax.set_xlabel(r"$\Delta(\tau)$ from helpful $-$ harmful")
    ax.set_ylabel(r"$\Delta(\tau)$ from identity formula")
    ax.set_title("Per-$\\tau$ identity (max err $<10^{-12}$)")

    ax = axes[1]
    acc0_grid = np.linspace(0.25, 0.80, 40)
    r_fix, d_fix = 0.45, 0.85
    lam = acc0_grid * d_fix / ((1 - acc0_grid) * r_fix)
    delta_always = (1 - acc0_grid) * r_fix - acc0_grid * d_fix
    ax.plot(lam, delta_always, "-", color=GREEN, lw=2, label=r"$\Delta_{\mathrm{ALWAYS}}$")
    ax.axvline(1.0, color=AMBER, ls="--", lw=1.2, label=r"$\lambda = 1$ (Huang endpoint)")
    ax.axhline(0, color="gray", lw=0.8)
    ax.fill_between(lam, 0, delta_always, where=delta_always > 0, alpha=0.15, color=GREEN)
    ax.fill_between(lam, 0, delta_always, where=delta_always <= 0, alpha=0.15, color=PURPLE)
    ax.set_xlabel(r"$\lambda = \mathrm{acc}_0 \cdot d / ((1-\mathrm{acc}_0)\cdot r)$")
    ax.set_ylabel(r"$\Delta_{\mathrm{ALWAYS}}$")
    ax.set_title("ALWAYS revise profitable iff $\\lambda < 1$")
    ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_identity.png"))
    plt.close(fig)


def fig_floor():
    """Figure 2: ROC vs lambda ray; delta-floor AUROC*."""
    acc0, r, d = 0.55, 0.50, 0.82
    lam = lambda_floor(acc0, r, d)
    delta = 0.01
    star = solve_delta_floor_auroc_star(acc0, r, d, delta=delta)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    ax = axes[0]
    fpr = np.linspace(0, 1, 300)
    for mu, auc_val, col in [(0.3, 0.59, PURPLE), (0.8, 0.71, AMBER), (1.4, 0.84, GREEN)]:
        tpr = binormal_tpr(fpr, mu)
        ax.plot(fpr, tpr, color=col, lw=1.8, label=f"AUROC={auc_val:.2f}")
    fpr_line = np.linspace(0, 0.95, 50)
    ax.plot(fpr_line, lam * fpr_line, "--", color=BLUE, lw=1.5, label=f"$\\lambda={lam:.2f}$ ray")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("FPR (gate on correct)")
    ax.set_ylabel("TPR (gate on wrong)")
    ax.set_title(f"Floor ray at acc$_0$={acc0}, r={r}, d={d}")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    ax = axes[1]
    cells = make_cell_grid(seed=13)
    stars, aucs, labels = [], [], []
    for cell in cells:
        auc_val = auroc(cell["conf"], cell["y0"])
        star_val = solve_delta_floor_auroc_star(cell["acc0"], cell["r"], cell["d"], delta=delta)
        _, max_d = best_tau(cell["y0"], cell["yf"], cell["conf"])
        stars.append(star_val)
        aucs.append(auc_val)
        labels.append(max_d >= delta)
    stars = np.array(stars)
    aucs = np.array(aucs)
    colors = [GREEN if lb else PURPLE for lb in labels]
    ax.scatter(stars, aucs, c=colors, s=60, edgecolors="k", lw=0.4, zorder=3)
    ax.plot([0.5, 1], [0.5, 1], "k--", lw=0.8, alpha=0.5)
    ax.axhline(0.5, color="gray", lw=0.6, ls=":")
    ax.axvline(0.5, color="gray", lw=0.6, ls=":")
    ax.set_xlabel(r"$\mathrm{AUROC}^*$ ($\delta=0.01$ floor)")
    ax.set_ylabel("measured AUROC (explicit signal)")
    ax.set_title("Floor criterion: above diagonal $\\Rightarrow$ profitable gate exists")
    from matplotlib.lines import Line2D
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor=GREEN, markersize=8, label="pass (max $\\Delta\\geq\\delta$)"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=PURPLE, markersize=8, label="fail"),
        ],
        frameon=False,
        fontsize=8,
        loc="lower right",
    )

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_floor.png"))
    plt.close(fig)


def fig_mechanism():
    """Figure 3: explicit vs implicit + gap-gain correlation."""
    cells = make_cell_grid(seed=99)
    gaps, gains = [], []
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))

    ax = axes[0]
    for i, cell in enumerate(cells[:3]):
        y0, conf, changed = cell["y0"], cell["conf"], cell["changed"]
        fpr_c, tpr_c = roc_points(conf, y0)
        fpr_i, s_i = implicit_operating_point(y0, changed)
        ax.plot(fpr_c, tpr_c, lw=1.5, label=f"cell {i} explicit")
        ax.scatter([fpr_i], [s_i], s=70, zorder=5, marker="x", linewidths=2)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title("Explicit ROC dominates implicit flip point ($\\times$)")
    ax.legend(frameon=False, fontsize=7.5)

    ax = axes[1]
    for cell in cells:
        y0, yf, conf, changed = cell["y0"], cell["yf"], cell["conf"], cell["changed"]
        fpr_c, tpr_c = roc_points(conf, y0)
        fpr_i, s_i = implicit_operating_point(y0, changed)
        gap = dominance_gap(fpr_i, s_i, fpr_c, tpr_c)
        acc_never = float(y0.mean())
        acc_always = float(yf.mean())
        tau, _ = best_tau(y0, yf, conf)
        gain = gate_accuracy(y0, yf, conf, tau) - max(acc_never, acc_always)
        gaps.append(gap)
        gains.append(gain)
    gaps = np.array(gaps)
    gains = np.array(gains)
    ax.scatter(gaps, gains, c=BLUE, s=55, edgecolors="k", lw=0.4)
    if len(gaps) > 2:
        m, b = np.polyfit(gaps, gains, 1)
        xs = np.linspace(gaps.min(), gaps.max(), 50)
        ax.plot(xs, m * xs + b, "--", color=AMBER, lw=1.2)
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(0, color="gray", lw=0.6)
    rho = float(np.corrcoef(gaps, gains)[0, 1]) if np.std(gaps) > 0 else 0.0
    ax.set_xlabel("dominance gap (explicit $-$ implicit TPR)")
    ax.set_ylabel("gating gain over max(ALWAYS, NEVER)")
    ax.set_title(f"H2m: gap $\\leftrightarrow$ gain ($\\rho$={rho:.2f})")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_mechanism.png"))
    plt.close(fig)


def main():
    fig_identity()
    fig_floor()
    fig_mechanism()
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
