"""Checkpoint-level robustness checks for the C2 floor-vs-capable tier
contrast (2026-07-26 coauthor-review round), addressing a specific critique
of `gee_scale_contrast.py`'s GEE model: clustering by *cell* corrects for
within-cell row correlation, but the 6 floor-tier and 6 capable-tier cells
in the matched-task grid come from only **4 distinct checkpoints**
(0.8B, 2B, 4B, 9B) x 3 tasks (gsm8k, mmlu, arc) -- so the GEE's asymptotic
p-values (n=12 "clusters") should not be read as if they came from 12
independent replicates, and the tier contrast is confounded with checkpoint
identity (only one checkpoint was evaluated per scale point).

Three checks, all reusing the same row-level data as gee_scale_contrast.py:

1. Task-paired analysis: for each of the 3 matched tasks, the floor-tier
   checkpoints' (0.8B+2B) mean content-change/harmful rate minus the
   capable-tier checkpoints' (4B+9B) mean, then a sign test across the 3
   task-level differences. This treats *task* as the unit shared across
   tiers, complementing the GEE's per-row task control.
2. Exact checkpoint-level permutation test: pool rows by checkpoint
   (collapsing across tasks) to get one change-rate and one harmful-rate
   per checkpoint (4 numbers), then enumerate all C(4,2)=6 ways to split
   the 4 checkpoints into two groups of 2 and compare the observed
   floor-vs-capable split's statistic to the other 5. With only 4
   checkpoints this test is exact but has a hard p-value floor of 1/6 --
   reported as such rather than papered over with an asymptotic p.
3. Checkpoint-clustered bootstrap: resample checkpoints (not rows) with
   replacement within each tier, recomputing the floor-vs-capable odds
   ratio each time, as a nonparametric cross-check on the GEE's
   model-based CI that respects checkpoint-level (not just row-level)
   clustering.

Usage:
  uv run --with numpy --with scipy --with pandas python tier_contrast_robustness.py
"""
from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_core import PLACEHOLDER_STRINGS  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FLOOR_SCALES = ("0.8b", "2b")
CAPABLE_SCALES = ("4b", "9b")
TASKS = ("gsm8k", "mmlu", "arc")
SEED = 2026
B = 10_000


def is_bad(ans) -> bool:
    return ans is None or (isinstance(ans, str) and any(p in ans for p in PLACEHOLDER_STRINGS))


def parse_cell(stem: str) -> tuple[str, str] | None:
    m = re.match(r"qwen35_(0\.8b|2b|4b|9b)_(gsm8k|mmlu|arc)$", stem)
    if not m:
        return None
    return m.group(1), m.group(2)


def load_rows() -> pd.DataFrame:
    rows_out = []
    for path in sorted(DATA_DIR.glob("stage2_qwen35_*.jsonl")):
        stem = path.stem.replace("stage2_", "")
        parsed = parse_cell(stem)
        if parsed is None:
            continue
        scale, task = parsed
        tier = "floor" if scale in FLOOR_SCALES else "capable"
        rows = [json.loads(l) for l in path.open() if l.strip()]
        for r in rows:
            if is_bad(r.get("a0_answer")) or is_bad(r.get("yf_answer")):
                continue
            changed = int(str(r["a0_answer"]).strip() != str(r["yf_answer"]).strip())
            harmful = int(r["y0"] == 1 and r["yf"] == 0)
            rows_out.append({"cell": stem, "tier": tier, "scale": scale, "task": task,
                              "changed": changed, "harmful": harmful})
    return pd.DataFrame(rows_out)


def task_paired_analysis(df: pd.DataFrame) -> dict:
    """Per-task floor-mean minus capable-mean, sign test across tasks."""
    per_cell = df.groupby(["scale", "task"])[["changed", "harmful"]].mean()
    diffs = {"changed": [], "harmful": []}
    per_task = {}
    for task in TASKS:
        floor_mean_c = np.mean([per_cell.loc[(s, task), "changed"] for s in FLOOR_SCALES])
        capable_mean_c = np.mean([per_cell.loc[(s, task), "changed"] for s in CAPABLE_SCALES])
        floor_mean_h = np.mean([per_cell.loc[(s, task), "harmful"] for s in FLOOR_SCALES])
        capable_mean_h = np.mean([per_cell.loc[(s, task), "harmful"] for s in CAPABLE_SCALES])
        d_c = float(floor_mean_c - capable_mean_c)
        d_h = float(floor_mean_h - capable_mean_h)
        diffs["changed"].append(d_c)
        diffs["harmful"].append(d_h)
        per_task[task] = {"delta_changed": d_c, "delta_harmful": d_h}

    out = {"per_task": per_task}
    for outcome in ("changed", "harmful"):
        vals = diffs[outcome]
        n_pos = sum(1 for v in vals if v > 0)
        n = len(vals)
        # two-sided sign test against p=0.5; with n=3 this floors at 0.25
        res = binomtest(n_pos, n, 0.5, alternative="two-sided")
        out[outcome] = {"diffs": vals, "n_tasks": n, "n_positive": n_pos, "sign_test_p": res.pvalue}
    return out


def checkpoint_permutation(df: pd.DataFrame) -> dict:
    """Pool rows by checkpoint (across tasks); exact permutation over the
    C(4,2)=6 ways to split 4 checkpoints into two groups of 2."""
    per_ckpt = df.groupby("scale")[["changed", "harmful"]].mean()
    checkpoints = list(per_ckpt.index)
    assert set(checkpoints) == set(FLOOR_SCALES) | set(CAPABLE_SCALES)

    out = {}
    for outcome in ("changed", "harmful"):
        vals = per_ckpt[outcome].to_dict()
        observed_floor = np.mean([vals[s] for s in FLOOR_SCALES])
        observed_capable = np.mean([vals[s] for s in CAPABLE_SCALES])
        observed_stat = observed_floor - observed_capable

        all_splits = list(itertools.combinations(checkpoints, 2))
        n_splits_total = 0
        n_at_least_as_extreme = 0
        split_stats = []
        seen_partitions = set()
        for group_a in all_splits:
            group_b = tuple(c for c in checkpoints if c not in group_a)
            partition_key = frozenset([frozenset(group_a), frozenset(group_b)])
            if partition_key in seen_partitions:
                continue  # each unordered partition counted once
            seen_partitions.add(partition_key)
            stat = np.mean([vals[s] for s in group_a]) - np.mean([vals[s] for s in group_b])
            split_stats.append((group_a, group_b, float(stat)))
            n_splits_total += 1
            if abs(stat) >= abs(observed_stat) - 1e-12:
                n_at_least_as_extreme += 1

        p_exact = n_at_least_as_extreme / n_splits_total
        out[outcome] = {
            "checkpoint_rates": vals,
            "observed_floor_vs_capable_diff": float(observed_stat),
            "n_distinct_partitions": n_splits_total,
            "p_exact_two_sided": p_exact,
            "p_floor_given_4_checkpoints": 1.0 / n_splits_total,
            "all_partition_stats": split_stats,
        }
    return out


def checkpoint_cluster_bootstrap(df: pd.DataFrame, B: int = B, seed: int = SEED) -> dict:
    """Resample checkpoints (not rows) with replacement within each tier;
    recompute the floor-vs-capable odds ratio (pooling all rows from the
    resampled checkpoints) each iteration."""
    rng = np.random.default_rng(seed)
    per_ckpt_counts = {}
    for scale in FLOOR_SCALES + CAPABLE_SCALES:
        sub = df[df["scale"] == scale]
        per_ckpt_counts[scale] = {
            "n": len(sub),
            "changed": int(sub["changed"].sum()),
            "harmful": int(sub["harmful"].sum()),
        }

    out = {}
    for outcome in ("changed", "harmful"):
        ors = np.empty(B)
        for b in range(B):
            floor_draw = rng.choice(FLOOR_SCALES, size=len(FLOOR_SCALES), replace=True)
            capable_draw = rng.choice(CAPABLE_SCALES, size=len(CAPABLE_SCALES), replace=True)
            fn = sum(per_ckpt_counts[s]["n"] for s in floor_draw)
            fk = sum(per_ckpt_counts[s][outcome] for s in floor_draw)
            cn = sum(per_ckpt_counts[s]["n"] for s in capable_draw)
            ck = sum(per_ckpt_counts[s][outcome] for s in capable_draw)
            # add-0.5 continuity correction to avoid divide-by-zero on all-0 draws
            p_floor = (fk + 0.5) / (fn + 1.0)
            p_capable = (ck + 0.5) / (cn + 1.0)
            odds_floor = p_floor / (1 - p_floor)
            odds_capable = p_capable / (1 - p_capable)
            ors[b] = odds_floor / odds_capable
        out[outcome] = {
            "median_or": float(np.median(ors)),
            "ci95": [float(np.percentile(ors, 2.5)), float(np.percentile(ors, 97.5))],
            "note": "resamples only 2 checkpoints per tier with replacement -- "
                    "the resampling distribution has few distinct support points "
                    "(at most 3 combos per tier), disclosed rather than smoothed over",
        }
    return out


def main() -> None:
    df = load_rows()
    print(f"n_rows={len(df)}, checkpoints={sorted(df['scale'].unique())}, tasks={sorted(df['task'].unique())}")

    print("\n=== 1. Task-paired analysis (n=3 tasks, sign test) ===")
    tp = task_paired_analysis(df)
    for outcome in ("changed", "harmful"):
        r = tp[outcome]
        print(f"{outcome}: per-task floor-minus-capable diffs = {[round(v, 4) for v in r['diffs']]}, "
              f"{r['n_positive']}/{r['n_tasks']} positive, sign-test p = {r['sign_test_p']:.3f} "
              f"(floor at n=3: 0.25)")

    print("\n=== 2. Exact checkpoint-level permutation (C(4,2)=6 splits) ===")
    cp = checkpoint_permutation(df)
    for outcome in ("changed", "harmful"):
        r = cp[outcome]
        print(f"{outcome}: checkpoint rates = {{{', '.join(f'{k}:{v:.3f}' for k, v in r['checkpoint_rates'].items())}}}")
        print(f"  observed floor-vs-capable diff = {r['observed_floor_vs_capable_diff']:+.4f}, "
              f"exact p (two-sided) = {r['p_exact_two_sided']:.3f} "
              f"(hard floor with 4 checkpoints: {r['p_floor_given_4_checkpoints']:.3f})")

    print("\n=== 3. Checkpoint-clustered bootstrap (B=10000) on odds ratio ===")
    bs = checkpoint_cluster_bootstrap(df)
    for outcome in ("changed", "harmful"):
        r = bs[outcome]
        print(f"{outcome}: median OR = {r['median_or']:.2f}x, 95% CI [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]")

    out_path = DATA_DIR / "tier_contrast_robustness.json"
    out_path.write_text(json.dumps({
        "task_paired": tp,
        "checkpoint_permutation": {k: {kk: vv for kk, vv in v.items() if kk != "all_partition_stats"}
                                    for k, v in cp.items()},
        "checkpoint_bootstrap": bs,
    }, indent=2, default=float))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
