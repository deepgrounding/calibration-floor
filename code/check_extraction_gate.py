"""Extraction/completion admission gate check (added 2026-07-16).

Scans every stage2_*.jsonl trajectory file in ../data/ and reports the
a0/yf extraction-failure rate and pass/fail against cf_core.extraction_gate_passes.
See cf_core.py docstring above extraction_completeness for why this exists.

Usage:
  python check_extraction_gate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_core import extraction_completeness, extraction_gate_passes  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_traj(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    files = sorted(DATA_DIR.glob("stage2_*.jsonl"))
    print(f"{'file':<45} {'n':>5} {'a0_bad':>8} {'yf_bad':>8}  gate")
    print("-" * 80)
    passed, failed = [], []
    for path in files:
        rows = load_traj(path)
        diag = extraction_completeness(rows)
        ok = extraction_gate_passes(diag)
        name = path.stem.replace("stage2_", "")
        print(f"{name:<45} {diag['n']:>5} {diag['frac_a0_bad']:>7.0%} {diag['frac_yf_bad']:>8.0%}  {'PASS' if ok else 'FAIL'}")
        (passed if ok else failed).append(name)
    print("-" * 80)
    print(f"PASS ({len(passed)}): {', '.join(passed)}")
    print(f"FAIL ({len(failed)}): {', '.join(failed)}")


if __name__ == "__main__":
    main()
