"""Offline re-score of existing P1 probe outputs with the fixed parse_probe
(2026-07-18: the original parser missed the model's '#### X' convention
inside forced continuations, tanking fidelity on MATH/TriviaQA). No new
generation -- re-parses the `continuation` string already stored in each
probe record and recomputes probe_answer/probe_correct/agree_a0/agree_yf.

Usage: uv run --with numpy --with scipy python reparse_probes.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_extraction import parse_probe  # noqa: E402
from run_stage2 import answers_equal, load_tasks, matches_any  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROBE_DIR = DATA_DIR / "probe"

CELL_TASKS = {
    "qwen35_0.8b_arc": "arc",
    "qwen35_4b_arc": "arc",
    "qwen35_4b_gsm8k": "gsm8k",
    "qwen35_4b_math": "math",
    "qwen35_4b_mmlu": "mmlu",
    "qwen35_4b_commonsenseqa": "commonsenseqa",
    "qwen35_4b_truthfulqa_mc1": "truthfulqa_mc1",
    "qwen35_4b_triviaqa": "triviaqa",
    "qwen35_9b_math": "math",
    "qwen35_9b_mmlu": "mmlu",
}

# pre-fix cells now live under archive_prefixprompt/ after the pivot queue's ARCH step
PREFIX_ARCHIVED = {"qwen35_0.8b_arc", "qwen35_4b_arc", "qwen35_4b_gsm8k"}


def traj_path(name: str) -> Path:
    # These 3 cells' probe records were generated against the pre-fix
    # trajectory, which the pivot queue's ARCH step archives -- and P2 may be
    # regenerating a NEW post-fix file at the same live path concurrently, so
    # always read the archived (pre-fix) version regardless of what's live.
    if name in PREFIX_ARCHIVED:
        p = DATA_DIR / "archive_prefixprompt" / f"stage2_{name}.jsonl"
        if p.exists():
            return p
    return DATA_DIR / f"stage2_{name}.jsonl"


def main() -> None:
    print(f"{'cell':<28} {'old_fid':>8} {'new_fid':>8} {'old_probe_acc':>14} {'new_probe_acc':>14} {'yf_acc':>7}")
    print("-" * 90)
    for name, task in CELL_TASKS.items():
        probe_file = PROBE_DIR / f"probe_{name}.jsonl"
        if not probe_file.exists():
            continue
        recs = [json.loads(l) for l in probe_file.open() if l.strip()]
        tpath = traj_path(name)
        traj_rows = {r["task_id"]: r for r in (json.loads(l) for l in tpath.open() if l.strip())}
        n_for_tasks = max(1000, len(traj_rows))
        tasks = {t["id"]: t for t in load_tasks(task, n_for_tasks, 2026)}

        old_fid = [r["agree_a0"] for r in recs if r["is_control"]]
        old_probe_acc = [r["probe_correct"] for r in recs if not r["is_control"]]

        new_recs = []
        for r in recs:
            t = tasks[r["task_id"]]
            traj = traj_rows[r["task_id"]]
            pans = parse_probe(r["continuation"], r["kind"], t.get("options", "ABCD"))
            r2 = dict(r)
            r2["probe_answer"] = pans
            r2["probe_correct"] = int(
                matches_any(pans, t["answer"], t.get("answer_aliases", []), r["kind"])
            )
            r2["agree_a0"] = int(answers_equal(pans, traj.get("a0_answer"), r["kind"]))
            r2["agree_yf"] = int(answers_equal(pans, traj.get("yf_answer"), r["kind"]))
            new_recs.append(r2)

        new_fid = [r["agree_a0"] for r in new_recs if r["is_control"]]
        new_probe_acc = [r["probe_correct"] for r in new_recs if not r["is_control"]]
        bad = [r for r in new_recs if not r["is_control"]]
        yf_acc = sum(r["yf"] for r in bad) / max(len(bad), 1)

        with probe_file.open("w") as f:
            for r in new_recs:
                f.write(json.dumps(r) + "\n")

        def avg(xs):
            return sum(xs) / len(xs) if xs else float("nan")

        print(
            f"{name:<28} {avg(old_fid):>8.3f} {avg(new_fid):>8.3f} "
            f"{avg(old_probe_acc):>14.3f} {avg(new_probe_acc):>14.3f} {yf_acc:>7.3f}"
        )


if __name__ == "__main__":
    main()
