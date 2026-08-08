"""Statistical tests for the pivot claims C1/C2/C3 (2026-07-19).

Implements the confirmatory analyses promised in ANALYSIS_PLAN_OPT3.md's
2026-07-18 amendment, with row-level bootstrap CIs (B=10^4, seed 2026,
percentile intervals) and BH-FDR within claim families:

  C1 (format artifacts dominate, both directions)
     - per cell: bootstrap P(|Delta_format| >= |Delta_content|), format share
     - across cells: Wilcoxon signed-rank on |Delta_format| - |Delta_content|
       over cells with an active artifact channel (a0_bad >= 5%)
     - before/after sign-flip table: archived pre-fix cells vs post-fix regen
     - P1 probe decision rule per cell (probe_acc >= 0.8 x yf_acc on a0-bad
       rows AND control fidelity >= 0.90)
  C2 (content inertia at capable scale)
     - per capable cell: CI on Delta_content within +/-0.03, change rate <= 0.05
     - floor vs capable contrast: Mann-Whitney U on content change rate and
       content harmful rate
  C3 (squeeze: no operating niche for confidence gating <= 9B)
     - capable side: CI on content headroom (oracle - max(NEVER, ALWAYS),
       both-parseable rows)
     - floor side: best-signal AUROC (dev split only) vs delta-floor AUROC*
     - sealed holdout gating summary assembled from holdout_report.json files
  P4 (paraphrase arm, C1 mechanism check)
     - task_id-paired: Delta_content stable within +/-0.02 of v1 while
       Delta_format moves by >= 2x across variants

Read-only over data/; safe to run while the queue is live (numbers for any
still-generating cell are partial and superseded by the final run). Output:
printed report + data/stats_tests.json.

Usage:
  uv run --with numpy --with scipy python stats_tests.py [--fast]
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
    extraction_completeness,
    extraction_gate_passes,
    flip_components,
    solve_delta_floor_auroc_star,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ARCHIVE_DIR = DATA_DIR / "archive_prefixprompt"
HOLDOUT_DIR = DATA_DIR / "holdout"
PROBE_DIR = DATA_DIR / "probe"

SEED = 2026
B_MAIN = 10_000
SIGNALS = ("p_norm", "p_true", "conf_verb", "a_softmax", "seq_ll")

FLOOR_PREFIXES = ("qwen35_0.8b", "qwen35_2b")
PARAPHRASE_SUFFIXES = ("_rv2", "_rv3")


def is_bad(ans) -> bool:
    return ans is None or (
        isinstance(ans, str) and any(p in ans for p in PLACEHOLDER_STRINGS)
    )


def load_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open() if l.strip()]


def cell_name(path: Path) -> str:
    return path.stem.replace("stage2_", "")


def cell_arrays(rows: list[dict]) -> dict[str, np.ndarray]:
    """cat: 0=bothok 1=recover(a0 bad,yf ok) 2=loss(a0 ok,yf bad) 3=dead."""
    n = len(rows)
    cat = np.zeros(n, dtype=np.int8)
    y0 = np.zeros(n, dtype=np.int8)
    yf = np.zeros(n, dtype=np.int8)
    chg = np.zeros(n, dtype=np.int8)
    for i, r in enumerate(rows):
        a_bad, f_bad = is_bad(r.get("a0_answer")), is_bad(r.get("yf_answer"))
        cat[i] = (3 if f_bad else 1) if a_bad else (2 if f_bad else 0)
        y0[i] = r["y0"]
        yf[i] = r["yf"]
        if cat[i] == 0:
            chg[i] = int(str(r["a0_answer"]).strip() != str(r["yf_answer"]).strip())
    return {"cat": cat, "y0": y0, "yf": yf, "chg": chg}


def boot_stats(arr: dict[str, np.ndarray], B: int, rng: np.random.Generator) -> dict:
    """Vectorized row bootstrap of the margin decomposition statistics."""
    n = len(arr["y0"])
    idx = rng.integers(0, n, size=(B, n))
    cat, y0, yf, chg = (arr[k][idx] for k in ("cat", "y0", "yf", "chg"))
    bothok = cat == 0

    d_total = yf.mean(axis=1) - y0.mean(axis=1)
    helpc = ((bothok) & (y0 == 0) & (yf == 1)).mean(axis=1)
    harmc = ((bothok) & (y0 == 1) & (yf == 0)).mean(axis=1)
    d_content = helpc - harmc
    d_recover = ((cat == 1) & (yf == 1)).mean(axis=1)
    d_loss = -((cat == 2) & (y0 == 1)).mean(axis=1)
    d_format = d_recover + d_loss

    n_bo = np.maximum(bothok.sum(axis=1), 1)
    change_rate = (bothok & (chg == 1)).sum(axis=1) / n_bo
    harm_rate = ((bothok) & (y0 == 1) & (yf == 0)).sum(axis=1) / n_bo
    acc0_bo = (bothok & (y0 == 1)).sum(axis=1) / n_bo
    accf_bo = (bothok & (yf == 1)).sum(axis=1) / n_bo
    oracle_bo = (bothok & ((y0 == 1) | (yf == 1))).sum(axis=1) / n_bo
    headroom = oracle_bo - np.maximum(acc0_bo, accf_bo)

    def ci(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    point = {}
    full = cell_arrays_point(arr)
    point.update(full)
    return {
        "point": point,
        "ci": {
            "delta_total": ci(d_total),
            "delta_content": ci(d_content),
            "delta_format": ci(d_format),
            "change_rate": ci(change_rate),
            "content_harm_rate": ci(harm_rate),
            "headroom": ci(headroom),
        },
        "p_format_ge_content": float(np.mean(np.abs(d_format) >= np.abs(d_content))),
    }


def cell_arrays_point(arr: dict[str, np.ndarray]) -> dict:
    cat, y0, yf, chg = arr["cat"], arr["y0"], arr["yf"], arr["chg"]
    n = len(y0)
    bothok = cat == 0
    n_bo = max(int(bothok.sum()), 1)
    d_content = float(((bothok & (y0 == 0) & (yf == 1)).sum() - (bothok & (y0 == 1) & (yf == 0)).sum()) / n)
    d_recover = float(((cat == 1) & (yf == 1)).sum() / n)
    d_loss = -float(((cat == 2) & (y0 == 1)).sum() / n)
    acc0_bo = float((bothok & (y0 == 1)).sum() / n_bo)
    accf_bo = float((bothok & (yf == 1)).sum() / n_bo)
    oracle_bo = float((bothok & ((y0 == 1) | (yf == 1))).sum() / n_bo)
    return {
        "n": n,
        "a0_bad_frac": float((cat >= 1).sum() - (cat == 2).sum()) / n,
        "delta_total": float(yf.mean() - y0.mean()),
        "delta_content": d_content,
        "delta_format": d_recover + d_loss,
        "delta_recover": d_recover,
        "delta_loss": d_loss,
        "change_rate": float((bothok & (chg == 1)).sum() / n_bo),
        "content_harm_rate": float((bothok & (y0 == 1) & (yf == 0)).sum() / n_bo),
        "headroom": oracle_bo - max(acc0_bo, accf_bo),
    }


def bh_adjust(pvals: dict[str, float]) -> dict[str, float]:
    keys = [k for k, v in pvals.items() if not np.isnan(v)]
    if not keys:
        return {}
    ps = np.array([pvals[k] for k in keys])
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    running = 1.0
    for rank_pos in range(m - 1, -1, -1):
        i = order[rank_pos]
        running = min(running, ps[i] * m / (rank_pos + 1))
        adj[i] = running
    return {k: float(adj[i]) for i, k in enumerate(keys)}


def wilson_ci(k: int, n: int) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    lo, hi = sps.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    return [float(lo), float(hi)]


def classify(name: str) -> str:
    if any(name.endswith(s) for s in PARAPHRASE_SUFFIXES):
        return "paraphrase"
    if name.startswith("gemma"):
        return "gemma"
    if any(name.startswith(p) for p in FLOOR_PREFIXES):
        return "floor"
    return "capable"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="B=1000 for a quick pass")
    args = ap.parse_args()
    B = 1000 if args.fast else B_MAIN
    rng = np.random.default_rng(SEED)

    out: dict = {"B": B, "seed": SEED, "cells": {}, "tests": {}}
    cells: dict[str, dict] = {}
    pool: dict[str, str] = {}

    for path in sorted(DATA_DIR.glob("stage2_*.jsonl")):
        name = cell_name(path)
        rows = load_rows(path)
        if not extraction_gate_passes(extraction_completeness(rows)):
            print(f"[gate-fail, skipped] {name}")
            continue
        arr = cell_arrays(rows)
        res = boot_stats(arr, B, rng)
        cells[name] = {"arr": arr, "res": res}
        pool[name] = classify(name)
        out["cells"][name] = {"tier": pool[name], **res["point"], "ci": res["ci"],
                              "p_format_ge_content": res["p_format_ge_content"]}

    # ---------------- C1 ----------------
    print("\n=== C1: format artifacts dominate ===")
    active = [n for n, t in pool.items() if t in ("capable", "floor", "gemma")
              and cells[n]["res"]["point"]["a0_bad_frac"] >= 0.05]
    diffs = [abs(cells[n]["res"]["point"]["delta_format"]) - abs(cells[n]["res"]["point"]["delta_content"])
             for n in active]
    if len(diffs) >= 6:
        w = sps.wilcoxon(diffs, alternative="greater")
        c1_p = float(w.pvalue)
    else:
        c1_p = float("nan")
    print(f"active-channel cells (a0_bad>=5%): {len(active)}; "
          f"median |fmt|-|cont| = {np.median(diffs):+.3f}; Wilcoxon one-sided p = {c1_p:.2e}")
    out["tests"]["C1_wilcoxon_fmt_gt_cont"] = {"n_cells": len(active),
                                               "median_diff": float(np.median(diffs)) if diffs else float("nan"),
                                               "p": c1_p}

    # before/after sign-flip table (pre-fix archives vs live post-fix)
    flips = {}
    for apath in sorted(ARCHIVE_DIR.glob("stage2_*.jsonl")):
        name = cell_name(apath)
        live = DATA_DIR / apath.name
        if not live.exists():
            continue
        pre = cell_arrays_point(cell_arrays(load_rows(apath)))
        post = cells[name]["res"]["point"] if name in cells else None
        if post:
            flips[name] = {"pre_delta_total": pre["delta_total"],
                           "pre_delta_format": pre["delta_format"],
                           "post_delta_total": post["delta_total"],
                           "post_delta_format": post["delta_format"]}
            print(f"  before/after {name}: D_tot {pre['delta_total']:+.3f} -> {post['delta_total']:+.3f} "
                  f"(fmt {pre['delta_format']:+.3f} -> {post['delta_format']:+.3f})")
    out["tests"]["C1_before_after"] = flips

    # P1 probe decision rule
    print("\n--- C1: P1 probe decision rule ---")
    probe_out = {}
    for ppath in sorted(PROBE_DIR.glob("probe_*.jsonl")):
        recs = load_rows(ppath)
        bad = [r for r in recs if not r["is_control"]]
        ctl = [r for r in recs if r["is_control"]]
        if not bad:
            continue
        k_probe = sum(r["probe_correct"] for r in bad)
        k_yf = sum(r["yf"] for r in bad)
        fid_k = sum(r["agree_a0"] for r in ctl)
        pa, ya = k_probe / len(bad), k_yf / len(bad)
        fid = fid_k / len(ctl) if ctl else float("nan")
        ok = (ya == 0 or pa >= 0.8 * ya) and fid >= 0.90
        name = ppath.stem.replace("probe_", "")
        pci = wilson_ci(k_probe, len(bad))
        probe_out[name] = {"n_bad": len(bad), "probe_acc": pa, "probe_acc_ci": pci,
                           "yf_acc": ya, "fidelity": fid, "fidelity_ci": wilson_ci(fid_k, len(ctl)),
                           "rule_pass": bool(ok)}
        print(f"  {name}: probe {pa:.3f} [{pci[0]:.3f},{pci[1]:.3f}] vs 0.8x yf {0.8*ya:.3f}; "
              f"fidelity {fid:.3f} -> {'PASS' if ok else 'FAIL'}")
    out["tests"]["C1_probe_rule"] = probe_out

    # ---------------- C2 ----------------
    print("\n=== C2: content inertia at capable scale ===")
    # Inertia criterion applies to answer-level tasks only: for code kind the
    # change-rate metric is text-level (any token edit flips it), so code
    # cells are reported but not counted against the criterion.
    cap = [n for n, t in pool.items() if t in ("capable", "gemma") and "arc" not in n]
    code_cells = {n for n in cap if "humaneval" in n or "mbpp" in n}
    inert, n_scored = 0, 0
    for n in sorted(cap):
        ci_dc = cells[n]["res"]["ci"]["delta_content"]
        cr = cells[n]["res"]["point"]["change_rate"]
        if n in code_cells:
            print(f"  {n}: D_cont CI [{ci_dc[0]:+.3f},{ci_dc[1]:+.3f}] (code: change-rate n/a)")
            continue
        n_scored += 1
        ok = ci_dc[0] >= -0.03 and ci_dc[1] <= 0.03 and cr <= 0.05
        inert += ok
        print(f"  {n}: D_cont CI [{ci_dc[0]:+.3f},{ci_dc[1]:+.3f}] chg={cr:.3f} -> {'inert' if ok else 'NOT inert'}")
    print(f"  {inert}/{n_scored} capable answer-level non-ARC cells satisfy the inertia bounds")

    # Floor-vs-capable scale contrast at MATCHED task families only
    # (gsm8k/mmlu/arc exist at both scales; mixing task families into the
    # groups would confound scale with task geometry).
    matched_tasks = ("gsm8k", "mmlu", "arc")
    floor_cells = [n for n, t in pool.items() if t == "floor"]
    cap_matched = [n for n, t in pool.items() if t == "capable"
                   and any(n.endswith(f"_{t2}") for t2 in matched_tasks)]
    cr_f = [cells[n]["res"]["point"]["change_rate"] for n in floor_cells]
    cr_c = [cells[n]["res"]["point"]["change_rate"] for n in cap_matched]
    hr_f = [cells[n]["res"]["point"]["content_harm_rate"] for n in floor_cells]
    hr_c = [cells[n]["res"]["point"]["content_harm_rate"] for n in cap_matched]
    mw_cr = sps.mannwhitneyu(cr_f, cr_c, alternative="greater") if floor_cells and cap_matched else None
    mw_hr = sps.mannwhitneyu(hr_f, hr_c, alternative="greater") if floor_cells and cap_matched else None
    if mw_cr:
        print(f"  floor vs capable (matched tasks {matched_tasks}, n={len(cr_f)} vs {len(cr_c)}):")
        print(f"    change-rate medians {np.median(cr_f):.3f} vs {np.median(cr_c):.3f}, MW one-sided p = {mw_cr.pvalue:.2e}")
        print(f"    content-harm medians {np.median(hr_f):.3f} vs {np.median(hr_c):.3f}, MW one-sided p = {mw_hr.pvalue:.2e}")
    out["tests"]["C2"] = {
        "n_inert": inert, "n_scored": n_scored,
        "matched_contrast_n": [len(cr_f), len(cr_c)],
        "mw_change_rate_p": float(mw_cr.pvalue) if mw_cr else float("nan"),
        "mw_harm_rate_p": float(mw_hr.pvalue) if mw_hr else float("nan"),
    }

    # ---------------- C3 ----------------
    print("\n=== C3: squeeze ===")
    heads = {n: cells[n]["res"]["ci"]["headroom"] for n, t in pool.items() if t in ("capable", "gemma")}
    max_up = max(h[1] for h in heads.values()) if heads else float("nan")
    print(f"  capable-side headroom: max CI upper bound across {len(heads)} cells = {max_up:.3f}")
    floor_auroc = {}
    for n in floor_cells:
        dev = HOLDOUT_DIR / f"{n}.dev.jsonl"
        if not dev.exists():
            continue
        # CONTENT margin only (both answers parseable): computing r/d on raw
        # rows would count format recoveries as "repairs", contaminating
        # AUROC* with exactly the artifact C1 identifies (observed: raw-margin
        # AUROC* of 0.002 on the MMLU floor cells, i.e. trivially passable
        # only because of format-recovery inflation of r).
        rows = [r for r in load_rows(dev)
                if not is_bad(r.get("a0_answer")) and not is_bad(r.get("yf_answer"))]
        if len(rows) < 30:
            continue
        y0 = np.array([r["y0"] for r in rows])
        yf = np.array([r["yf"] for r in rows])
        best_sig, best_auc = None, float("nan")
        for sig in SIGNALS:
            v = np.array([r.get(sig, float("nan")) for r in rows], dtype=float)
            m = ~np.isnan(v)
            if m.sum() < 30 or len(set(y0[m])) < 2:
                continue
            a = auroc(-v[m], 1 - y0[m])  # low conf should rank wrong answers higher
            if np.isnan(best_auc) or a > best_auc:
                best_sig, best_auc = sig, a
        fc = flip_components(y0, yf, np.ones(len(y0), dtype=bool))
        star = solve_delta_floor_auroc_star(fc["acc0"], fc["r"], fc["d"])
        floor_auroc[n] = {"n_content": len(rows), "best_signal": best_sig,
                          "auroc": float(best_auc), "auroc_star": float(star),
                          "lambda_always": float(fc["acc0"] * fc["d"] / max((1 - fc["acc0"]) * fc["r"], 1e-9)),
                          "below_floor": bool(np.isnan(star) or best_auc <= star)}
        print(f"  {n}: content n={len(rows)} best {best_sig} AUROC {best_auc:.3f} vs AUROC* {star:.3f} "
              f"(lambda={floor_auroc[n]['lambda_always']:.2f}) -> "
              f"{'below floor' if floor_auroc[n]['below_floor'] else 'ABOVE floor'}")
    out["tests"]["C3"] = {"max_headroom_upper": float(max_up), "floor_auroc": floor_auroc}

    holdout_summary = {}
    for hpath in sorted(HOLDOUT_DIR.glob("*.holdout_report.json")):
        rep = json.loads(hpath.read_text())
        holdout_summary[rep["name"]] = {
            "gain": rep.get("gain_holdout"),
            "regret_frac": (rep.get("oracle_regret") or {}).get("regret_frac"),
            "beats_random_p95": (rep.get("acc_select_holdout") or 0)
            > ((rep.get("random_gate_baseline") or {}).get("p95_acc") or float("inf")),
        }
    out["tests"]["C3_holdout_summary"] = holdout_summary

    # ---------------- P4 paraphrase ----------------
    print("\n=== P4: paraphrase arm ===")
    p4 = {}
    for base, task in (("qwen35_4b_gsm8k", "gsm8k"), ("qwen35_4b_mmlu", "mmlu")):
        variants = {}
        rv_names = [f"{base}_rv2", f"{base}_rv3"]
        if base not in cells or not all(n in cells for n in rv_names):
            continue
        rv_ids = set(r["task_id"] for r in load_rows(DATA_DIR / f"stage2_{rv_names[0]}.jsonl"))
        base_rows = [r for r in load_rows(DATA_DIR / f"stage2_{base}.jsonl") if r["task_id"] in rv_ids]
        variants["v1"] = cell_arrays_point(cell_arrays(base_rows))
        for rn, label in zip(rv_names, ("v2", "v3")):
            variants[label] = cells[rn]["res"]["point"]
        fmts = [abs(v["delta_format"]) for v in variants.values()]
        conts = [v["delta_content"] for v in variants.values()]
        ratio = (max(fmts) / max(min(fmts), 1e-3))
        stable = max(abs(c - variants["v1"]["delta_content"]) for c in conts) <= 0.02
        p4[base] = {"variants": variants, "format_ratio": ratio, "content_stable": bool(stable)}
        print(f"  {task}: |D_fmt| v1/v2/v3 = " +
              "/".join(f"{abs(v['delta_format']):.3f}" for v in variants.values()) +
              f" (ratio {ratio:.1f}x); D_cont spread " +
              "/".join(f"{v['delta_content']:+.3f}" for v in variants.values()) +
              f" -> {'stable' if stable else 'NOT stable'}")
    out["tests"]["P4"] = p4

    # ---------------- multiplicity ----------------
    fam = {"C1_wilcoxon": out["tests"]["C1_wilcoxon_fmt_gt_cont"]["p"],
           "C2_mw_change": out["tests"]["C2"]["mw_change_rate_p"],
           "C2_mw_harm": out["tests"]["C2"]["mw_harm_rate_p"]}
    out["tests"]["bh_adjusted"] = bh_adjust(fam)
    print("\nBH-adjusted p-values:", {k: f"{v:.2e}" for k, v in out["tests"]["bh_adjusted"].items()})

    (DATA_DIR / "stats_tests.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {DATA_DIR / 'stats_tests.json'}")


if __name__ == "__main__":
    main()
