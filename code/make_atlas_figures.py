"""Cell-atlas and squeeze figures for the results section (2026-07-20).

fig_atlas.png   — 29-cell margin decomposition: signed stacked horizontal bars
                  (content / format-recover / format-loss) + a Delta_total dot,
                  grouped by tier. The additive identity makes stacking exact.
fig_squeeze.png — the C3 squeeze plane: content headroom (x) vs best-signal
                  AUROC surplus over the content-margin AUROC* (y) for the 25
                  sealed cells; the viable-gating quadrant is empty.

Inputs: data/margin_decomposition.json, data/loo_floor_prediction.json.
Palette (validated colorblind-safe, project convention): blue #2a78d6,
green #1baf7a, amber #eda100, purple #4a3aa7.

Usage:
  uv run --with matplotlib --with numpy python make_atlas_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGS = ROOT / "draft" / "figures"

BLUE, GREEN, AMBER, PURPLE = "#2a78d6", "#1baf7a", "#eda100", "#4a3aa7"
INK, MUTED = "#1a1a1a", "#6b6b6b"
DELTA = 0.01

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.8,
})


def norm_key(k: str) -> str:
    return k.replace("stage2_", "")


def label_of(key: str) -> str:
    k = key
    if k.startswith("gemma4_12b_"):
        base, fam = "Gemma-12B", k.replace("gemma4_12b_", "")
    else:
        parts = k.split("_", 1)
        base, fam = parts[0].upper().replace("0.8B", "0.8B"), parts[1]
    variant = ""
    for v in ("_rv2", "_rv3"):
        if fam.endswith(v):
            fam, variant = fam[: -len(v)], f" ({v[1:].replace('rv', 'v')})"
    names = {"gsm8k": "GSM8K", "math": "MATH", "mmlu": "MMLU", "arc": "ARC",
             "triviaqa": "TriviaQA", "commonsenseqa": "CommonsenseQA",
             "truthfulqa_mc1": "TruthfulQA", "humaneval": "HumanEval", "mbpp": "MBPP"}
    return f"{base} {names.get(fam, fam)}{variant}"


def tier_of(key: str) -> str:
    if key.startswith("gemma"):
        return "Gemma-12B (family check)"
    if key.endswith(("_rv2", "_rv3")):
        return "4B paraphrase arm"
    if key.startswith(("0.8b", "2b")):
        return "Floor scale (0.8B / 2B)"
    if key.startswith("9b"):
        return "Qwen3.5-9B"
    return "Qwen3.5-4B"


TIER_ORDER = ["Floor scale (0.8B / 2B)", "Qwen3.5-4B", "4B paraphrase arm",
              "Qwen3.5-9B", "Gemma-12B (family check)"]


def make_atlas() -> None:
    dec = {norm_key(k): v for k, v in json.loads((DATA / "margin_decomposition.json").read_text()).items()}
    rows = sorted(dec.items(), key=lambda kv: (TIER_ORDER.index(tier_of(kv[0])), label_of(kv[0])))

    fig, ax = plt.subplots(figsize=(7.2, 8.6), dpi=200)
    y = 0
    yticks, ylabels, separators = [], [], []
    last_tier = None
    for key, d in rows:
        tier = tier_of(key)
        if tier != last_tier:
            if last_tier is not None:
                separators.append(y - 0.5)
            ax.text(-0.245, y + 0.05, tier, fontsize=8.5, fontweight="bold",
                    color=INK, ha="left", va="center", clip_on=False)
            y += 1
            last_tier = tier
        parts = [("content", d["delta_content"], BLUE),
                 ("recover", d["delta_format_recover"], AMBER),
                 ("loss", d["delta_format_loss"], PURPLE)]
        pos_edge = neg_edge = 0.0
        for _, val, color in parts:
            if val >= 0:
                ax.barh(y, val, left=pos_edge, height=0.62, color=color,
                        edgecolor="white", linewidth=0.9, zorder=3)
                pos_edge += val
            else:
                ax.barh(y, val, left=neg_edge, height=0.62, color=color,
                        edgecolor="white", linewidth=0.9, zorder=3)
                neg_edge += val
        ax.plot(d["delta_total"], y, "o", color=INK, markersize=4.5, zorder=4)
        if abs(d["delta_total"]) >= 0.05:
            off = 0.012 if d["delta_total"] >= 0 else -0.012
            ax.text(d["delta_total"] + off, y, f"{d['delta_total']:+.3f}",
                    fontsize=7.2, color=INK, va="center",
                    ha="left" if off > 0 else "right", zorder=5)
        yticks.append(y)
        ylabels.append(label_of(key))
        y += 1

    for s in separators:
        ax.axhline(s + 0.5, color="#dddddd", linewidth=0.6, zorder=1)
    ax.axvline(0, color=MUTED, linewidth=0.9, zorder=2)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(-0.25, 0.25)
    ax.set_xlabel(r"contribution to $\Delta_{\mathrm{total}}$ (accuracy points)")
    ax.grid(axis="x", color="#eeeeee", linewidth=0.6, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)

    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE),
               plt.Rectangle((0, 0), 1, 1, color=AMBER),
               plt.Rectangle((0, 0), 1, 1, color=PURPLE),
               plt.Line2D([], [], marker="o", color=INK, linestyle="none", markersize=4.5)]
    ax.legend(handles, [r"$\Delta_{\mathrm{content}}$", r"$\Delta_{\mathrm{format\;recover}}$",
                        r"$\Delta_{\mathrm{format\;loss}}$", r"$\Delta_{\mathrm{total}}$"],
              loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_atlas.png", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIGS / 'fig_atlas.png'}")


def make_squeeze() -> None:
    loo = json.loads((DATA / "loo_floor_prediction.json").read_text())["cells"]
    dec = {norm_key(k): v for k, v in json.loads((DATA / "margin_decomposition.json").read_text()).items()}

    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=200)
    # viable niche: real headroom AND floor-passing signal. NOT empty: exactly
    # one sealed cell (9B TriviaQA) sits inside it, marginally -- see SS9.3.
    ax.add_patch(plt.Rectangle((DELTA, 0), 0.12 - DELTA, 0.92,
                               facecolor="#f2f2ee", zorder=0))
    ax.text(0.0685, 0.62, "viable gating niche\n(1 of 25 cells, marginal)",
            fontsize=9, color=MUTED, ha="center", va="center", style="italic")

    tiers = {
        "floor": dict(color=GREEN, marker="o", label="Floor (0.8B/2B)"),
        "capable": dict(color=BLUE, marker="s", label="Capable (Qwen 4B/9B)"),
        "gemma": dict(color=AMBER, marker="^", label="Gemma-12B"),
    }
    annotate = {"qwen35_4b_triviaqa": "4B TriviaQA", "qwen35_9b_humaneval": "9B HumanEval",
                "qwen35_9b_triviaqa": "9B TriviaQA", "qwen35_0.8b_arc": "0.8B ARC"}
    for name, c in loo.items():
        star = c["auroc_star"]
        surplus = c["auroc_dev"] - (star if star == star else 1.0)  # nan* -> unreachable, cap at 1.0
        mkey = name.replace("qwen35_", "")
        head = dec[mkey]["content_headroom"] if mkey in dec else dec[name]["content_headroom"]
        tier = ("gemma" if name.startswith("gemma")
                else "floor" if name.replace("qwen35_", "").startswith(("0.8b", "2b"))
                else "capable")
        st = tiers[tier]
        ax.plot(head, surplus, st["marker"], color=st["color"], markersize=7,
                markeredgecolor="white", markeredgewidth=1.0, zorder=3)
        if name in annotate:
            dx, dy, ha = (7, 4, "left")
            if name == "qwen35_9b_humaneval":
                dx, dy, ha = (-6, -13, "left")
            elif name == "qwen35_4b_triviaqa":
                dx, dy, ha = (9, 3, "left")
            ax.annotate(annotate[name], (head, surplus), textcoords="offset points",
                        xytext=(dx, dy), fontsize=7.5, color=INK, ha=ha)

    ax.axhline(0, color=MUTED, linewidth=0.9, zorder=1)
    ax.axvline(DELTA, color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    ax.text(DELTA + 0.001, -0.86, r"$\delta$ = 0.01", fontsize=7.5, color=MUTED, ha="left")
    ax.set_xlim(-0.005, 0.12)
    ax.set_ylim(-0.9, 0.92)
    ax.set_xlabel("content headroom  (oracle $-$ max(NEVER, ALWAYS), both-parseable rows)")
    ax.set_ylabel(r"signal surplus  (AUROC$_{\mathrm{best}}$ $-$ AUROC$^{*}$, content margin)")
    ax.grid(color="#eeeeee", linewidth=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Line2D([], [], marker=t["marker"], color=t["color"], linestyle="none",
                          markersize=7, markeredgecolor="white", label=t["label"])
               for t in tiers.values()]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_squeeze.png", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIGS / 'fig_squeeze.png'}")


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    make_atlas()
    make_squeeze()
