"""Grader-sensitivity check for MATH cells (2026-07-20): does a symbolic
CAS grader (sympy parse_latex + simplify) change the accuracy / margin
decomposition numbers reported under the project's default string-normalize
grader (run_stage2.answers_equal)?

Rationale (reviewer-requested): the primary extractor's `answers_equal` is a
lightweight string normalizer for MATH, not a symbolic-equivalence checker
(documented limitation in run_stage2.py). If a nontrivial fraction of
"wrong" MATH answers are actually algebraically equivalent to the gold
answer, the format margins reported in the paper could be partly an
artifact of an overly strict grader rather than pure extraction/format
failure -- this script quantifies that risk directly rather than leaving it
as an assumption.

For every MATH cell, re-grades every bothok row (both a0 and yf parseable
under the existing extractor) with the CAS grader, and reports:
  - how many string-grader "wrong" rows the CAS grader flips to "right"
    (and vice versa, which should be near-zero -- CAS should only ADD
    equivalences the string grader misses, not remove correct ones)
  - the resulting change in Delta_content, Delta_total under CAS grading

CAS parsing failures (either side doesn't parse as LaTeX) fall back to the
string-grader verdict for that row, logged as "cas_undetermined".

Usage:
  uv run --with sympy --with "antlr4-python3-runtime==4.11" --with numpy --with scipy \\
    python cas_grader_sensitivity.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import sympy
from sympy.parsing.latex import parse_latex

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_core import PLACEHOLDER_STRINGS  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MATH_CELLS = ["stage2_qwen35_4b_math.jsonl", "stage2_qwen35_9b_math.jsonl",
              "stage2_gemma4_12b_math.jsonl"]


def is_bad(ans) -> bool:
    return ans is None or (isinstance(ans, str) and any(p in ans for p in PLACEHOLDER_STRINGS))


def to_latex_ish(s: str) -> str:
    """MATH gold/pred strings are already close to LaTeX (e.g. '\\frac{1}{2}',
    '3.5', '-2'); parse_latex handles plain numerics fine too."""
    s = s.strip().strip("$")
    return s


def cas_equal(a: str, b: str) -> bool | None:
    """True/False if both sides parse; None if CAS can't determine (parse failure)."""
    try:
        ea = parse_latex(to_latex_ish(a))
        eb = parse_latex(to_latex_ish(b))
        diff = sympy.simplify(sympy.nsimplify(ea) - sympy.nsimplify(eb))
        return bool(diff == 0)
    except Exception:
        return None


def main() -> None:
    print(f"{'cell':<28} {'n_bothok':>9} {'cas_flip_wrong->right':>22} {'cas_flip_right->wrong':>22} "
          f"{'cas_undetermined':>17} {'D_content str':>14} {'D_content CAS':>14}")
    for name in MATH_CELLS:
        path = DATA_DIR / name
        if not path.exists():
            print(f"[skip, no file] {name}")
            continue
        rows = [json.loads(l) for l in path.open() if l.strip()]
        bothok = [r for r in rows if not is_bad(r.get("a0_answer")) and not is_bad(r.get("yf_answer"))]
        n = len(bothok)
        if n == 0:
            print(f"[skip, no bothok rows] {name}")
            continue

        flips_to_right, flips_to_wrong, undetermined = 0, 0, 0
        y0_cas, yf_cas = [], []
        for r in bothok:
            gold = str(r["ground_truth"])
            for side, ans_key, y_key, y_list in (("a0", "a0_answer", "y0", y0_cas), ("yf", "yf_answer", "yf", yf_cas)):
                str_verdict = bool(r[y_key])
                cas = cas_equal(str(r[ans_key]), gold)
                if cas is None:
                    undetermined += 1
                    y_list.append(str_verdict)
                    continue
                if cas and not str_verdict:
                    flips_to_right += 1
                elif not cas and str_verdict:
                    flips_to_wrong += 1
                y_list.append(cas)

        d_content_str = (
            sum(1 for r in bothok if r["y0"] == 0 and r["yf"] == 1) / n
            - sum(1 for r in bothok if r["y0"] == 1 and r["yf"] == 0) / n
        )
        d_content_cas = (
            sum(1 for a, b in zip(y0_cas, yf_cas) if not a and b) / n
            - sum(1 for a, b in zip(y0_cas, yf_cas) if a and not b) / n
        )
        print(f"{name.replace('stage2_', ''):<28} {n:>9} {flips_to_right:>22} {flips_to_wrong:>22} "
              f"{undetermined:>17} {d_content_str:>+14.4f} {d_content_cas:>+14.4f}")


if __name__ == "__main__":
    main()
