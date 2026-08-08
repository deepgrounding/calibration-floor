"""Clustered (GEE) replacement for the naive cross-cell Mann-Whitney U
contrast (2026-07-20), addressing reviewer critique: cells sharing a
checkpoint or task family are not independent replications, so treating
6 floor cells vs N capable cells as independent samples overstates power.

Row-level logistic GEE with an exchangeable working correlation, clustered
by `cell` (so within-cell rows are correlated, matching e.g. a repeated-
measures structure), predicting content-level change (bothok rows only)
from tier (floor vs capable) with model-size and task-family as covariates.
This is the same underlying claim as SS9.2's Mann-Whitney test but with the
non-independence of cells modeled explicitly rather than assumed away.

Usage:
  uv run --with statsmodels --with pandas --with numpy --with scipy \\
    python gee_scale_contrast.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Binomial

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_core import PLACEHOLDER_STRINGS  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MATCHED_TASKS = ("gsm8k", "mmlu", "arc")


def is_bad(ans) -> bool:
    return ans is None or (isinstance(ans, str) and any(p in ans for p in PLACEHOLDER_STRINGS))


def parse_cell(stem: str) -> tuple[str, str] | None:
    """'qwen35_0.8b_arc' -> ('0.8b','arc'); 'qwen35_4b_gsm8k' -> ('4b','gsm8k').
    Only matched-task-family cells (gsm8k/mmlu/arc) at floor+capable scale."""
    m = re.match(r"qwen35_(0\.8b|2b|4b|9b)_(gsm8k|mmlu|arc)$", stem)
    if not m:
        return None
    return m.group(1), m.group(2)


def main() -> None:
    rows_out = []
    for path in sorted(DATA_DIR.glob("stage2_qwen35_*.jsonl")):
        stem = path.stem.replace("stage2_", "")
        parsed = parse_cell(stem)
        if parsed is None:
            continue
        scale, task = parsed
        tier = "floor" if scale in ("0.8b", "2b") else "capable"
        rows = [json.loads(l) for l in path.open() if l.strip()]
        for r in rows:
            if is_bad(r.get("a0_answer")) or is_bad(r.get("yf_answer")):
                continue
            changed = int(str(r["a0_answer"]).strip() != str(r["yf_answer"]).strip())
            harmful = int(r["y0"] == 1 and r["yf"] == 0)
            rows_out.append({"cell": stem, "tier": tier, "scale": scale, "task": task,
                             "changed": changed, "harmful": harmful})

    df = pd.DataFrame(rows_out)
    print(f"n_rows={len(df)}, n_cells={df['cell'].nunique()}, tiers={df.groupby('tier')['cell'].nunique().to_dict()}")
    print(df.groupby(["tier", "cell"])[["changed", "harmful"]].mean().round(4))

    df["tier_floor"] = (df["tier"] == "floor").astype(int)

    for outcome in ("changed", "harmful"):
        print(f"\n=== GEE: {outcome} ~ tier_floor + C(task), cluster=cell, exchangeable ===")
        model = smf.gee(f"{outcome} ~ tier_floor + C(task)", groups="cell", data=df,
                         cov_struct=Exchangeable(), family=Binomial())
        res = model.fit()
        coef = res.params["tier_floor"]
        se = res.bse["tier_floor"]
        p = res.pvalues["tier_floor"]
        ci = res.conf_int().loc["tier_floor"]
        print(f"tier_floor coef (log-odds) = {coef:+.3f} (SE {se:.3f}), "
              f"95% CI [{ci[0]:+.3f},{ci[1]:+.3f}], p = {p:.3e}")
        print(f"  odds ratio floor-vs-capable = {np.exp(coef):.2f}x  "
              f"[{np.exp(ci[0]):.2f}, {np.exp(ci[1]):.2f}]")


if __name__ == "__main__":
    main()
