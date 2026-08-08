"""Summarize constrained_probe.py output against the original margin
decomposition (2026-07-20): does forcing ~100% parseability collapse
Delta_format to ~0 and Delta_total toward the already-reported Delta_content?

Usage: uv run --with numpy python analyze_constrained.py
"""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
CONSTRAINED_DIR = DATA / "constrained"

dec = json.loads((DATA / "margin_decomposition.json").read_text())


def norm_key(k):
    return k.replace("stage2_qwen35_", "").replace("stage2_", "")


dec = {norm_key(k): v for k, v in dec.items()}

print(f"{'cell':<20} {'n':>4} {'bad a0/yf orig':>15} {'bad a0/yf constr':>17} "
      f"{'D_tot orig':>11} {'D_content orig':>15} {'D_tot constr':>13}")
for path in sorted(CONSTRAINED_DIR.glob("constrained_qwen35_*.jsonl")):
    name = path.stem.replace("constrained_qwen35_", "").replace("constrained_", "")
    recs = [json.loads(l) for l in path.open() if l.strip()]
    n = len(recs)
    if n == 0:
        continue
    a0_bad_o = sum(1 for r in recs if r["a0_answer_original"] is None) / n
    yf_bad_o = sum(1 for r in recs if r["yf_answer_original"] is None) / n
    a0_bad_c = sum(1 for r in recs if r["a0_answer_constrained"] is None) / n
    yf_bad_c = sum(1 for r in recs if r["yf_answer_constrained"] is None) / n
    acc0_o = sum(r["a0_correct_original"] for r in recs) / n
    accf_o = sum(r["yf_correct_original"] for r in recs) / n
    acc0_c = sum(r["a0_correct_constrained"] for r in recs) / n
    accf_c = sum(r["yf_correct_constrained"] for r in recs) / n
    d_tot_o = accf_o - acc0_o
    d_tot_c = accf_c - acc0_c
    d_content_o = dec.get(name, {}).get("delta_content", float("nan"))
    print(f"{name:<20} {n:>4} {a0_bad_o:>6.1%}/{yf_bad_o:<6.1%} {a0_bad_c:>7.1%}/{yf_bad_c:<7.1%} "
          f"{d_tot_o:>+11.4f} {d_content_o:>+15.4f} {d_tot_c:>+13.4f}")
