"""Two-margin decomposition of the ALWAYS-revise effect (P0, added 2026-07-18).

Splits Delta_total = acc_ALWAYS - acc_NEVER into an exact additive
decomposition over four extraction categories:

  bothok   a0 parseable, yf parseable   -> content margin (true flips)
  recover  a0 bad,       yf parseable   -> format-repair gain  (+ mean yf)
  loss     a0 parseable, yf bad         -> format-loss harm    (- mean y0)
  dead     both bad                     -> 0 by scoring convention

Motivation: the apparent ALWAYS gains in the post-fix grid concentrate in
cells with high a0-bad rates, and vanish on parseable subsets — i.e. the
headline effect is format repair, not reasoning repair. This script makes
that decomposition exact and reports imputation bounds for the content
margin (what if a0-bad rows secretly agreed / disagreed with yf).

Usage:
  uv run --with numpy --with scipy python decompose_margins.py [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_core import (  # noqa: E402
    PLACEHOLDER_STRINGS,
    extraction_completeness,
    extraction_gate_passes,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def is_bad(ans) -> bool:
    if ans is None:
        return True
    if isinstance(ans, str) and any(p in ans for p in PLACEHOLDER_STRINGS):
        return True
    return False


def decompose(rows: list[dict]) -> dict:
    n = len(rows)
    cats = {"bothok": [], "recover": [], "loss": [], "dead": []}
    for r in rows:
        a_bad, f_bad = is_bad(r.get("a0_answer")), is_bad(r.get("yf_answer"))
        key = ("dead" if f_bad else "recover") if a_bad else ("loss" if f_bad else "bothok")
        cats[key].append(r)

    bo = cats["bothok"]
    n_bo = len(bo)
    helpful = sum(1 for r in bo if r["y0"] == 0 and r["yf"] == 1)
    harmful = sum(1 for r in bo if r["y0"] == 1 and r["yf"] == 0)
    changed = sum(
        1 for r in bo if str(r["a0_answer"]).strip() != str(r["yf_answer"]).strip()
    )
    recover_gain = sum(r["yf"] for r in cats["recover"])
    loss_harm = sum(r["y0"] for r in cats["loss"])

    d_content = (helpful - harmful) / n
    d_recover = recover_gain / n
    d_loss = -loss_harm / n
    d_total = sum(r["yf"] for r in rows) / n - sum(r["y0"] for r in rows) / n
    assert abs(d_total - (d_content + d_recover + d_loss)) < 1e-12, "decomposition broken"

    # Content-margin bounds under imputation of unparseable a0 truth:
    # lower: every recovered row secretly already had yf's answer (no flip);
    # upper: every recovered correct row was a genuine wrong->right flip and
    #        every loss row with y0=1 was a genuine right->wrong flip.
    d_content_lo = d_content - loss_harm / n
    d_content_hi = d_content + recover_gain / n

    # Content-margin oracle headroom (both-ok rows only, per-sample best):
    acc0_bo = sum(r["y0"] for r in bo) / max(n_bo, 1)
    accf_bo = sum(r["yf"] for r in bo) / max(n_bo, 1)
    oracle_bo = sum(max(r["y0"], r["yf"]) for r in bo) / max(n_bo, 1)

    return {
        "n": n,
        "n_bothok": n_bo,
        "frac_recover": len(cats["recover"]) / n,
        "frac_loss": len(cats["loss"]) / n,
        "frac_dead": len(cats["dead"]) / n,
        "delta_total": d_total,
        "delta_content": d_content,
        "delta_format_recover": d_recover,
        "delta_format_loss": d_loss,
        "delta_content_bounds": [d_content_lo, d_content_hi],
        "content_change_rate": changed / max(n_bo, 1),
        "content_helpful": helpful / max(n_bo, 1),
        "content_harmful": harmful / max(n_bo, 1),
        "acc0_bothok": acc0_bo,
        "accf_bothok": accf_bo,
        "oracle_bothok": oracle_bo,
        "content_headroom": oracle_bo - max(acc0_bo, accf_bo),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=DATA_DIR / "margin_decomposition.json")
    args = ap.parse_args()

    out = {}
    print(
        f"{'cell':<22} {'D_tot':>7} {'= cont':>7} {'+ recov':>7} {'+ loss':>7} "
        f"{'cont_bounds':>16} {'chg':>6} {'headrm':>7}"
    )
    print("-" * 90)
    for path in sorted(DATA_DIR.glob("stage2_*.jsonl")):
        rows = [json.loads(l) for l in path.open() if l.strip()]
        if not extraction_gate_passes(extraction_completeness(rows)):
            continue
        name = path.stem.replace("stage2_qwen35_", "")
        d = decompose(rows)
        out[name] = d
        lo, hi = d["delta_content_bounds"]
        print(
            f"{name:<22} {d['delta_total']:>+7.3f} {d['delta_content']:>+7.3f} "
            f"{d['delta_format_recover']:>+7.3f} {d['delta_format_loss']:>+7.3f} "
            f"[{lo:+.3f},{hi:+.3f}] {d['content_change_rate']:>6.3f} "
            f"{d['content_headroom']:>7.3f}"
        )
    args.json.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
