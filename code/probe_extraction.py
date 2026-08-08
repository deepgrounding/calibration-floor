"""P1 extraction probe (2026-07-18 pivot amendment).

For every a0-bad row (a0_answer None / echoed placeholder) in a trajectory
file, force a same-turn continuation of the ORIGINAL round-0 response:

  chat_prompt([user: task prompt]) + a0_text + "\n\nTherefore, my final answer is"

and parse the short greedy continuation as the probed answer. No new user
turn, no invitation to re-reason, tiny budget (32 tokens): if the probed
answer is correct at ~the rate the revision pass recovers these same rows
(acc_yf on a0-bad rows), the revision's apparent gain on them is answer
*extraction*, not reasoning repair — the model already held the answer and
only failed to emit it in the expected format.

Fidelity control: the same probe on a random subsample of a0-OK rows must
reproduce the already-extracted a0_answer (agreement >= 0.90 per the
amendment's decision rule), otherwise the probe itself is doing work.

Caveat: prompts are rebuilt with the CURRENT load_tasks; for pre-fix cells
the instruction wording differed slightly from what a0_text originally
followed. The probe conditions almost entirely on a0_text, so this is
acceptable for an extraction audit (noted in the amendment).

Usage:
  PYTHONUNBUFFERED=1 uv run --with mlx-lm --with mlx --with numpy --with scipy --with datasets \\
    python probe_extraction.py --model mlx-community/Qwen3.5-4B-4bit \\
    --traj ../data/stage2_qwen35_4b_mmlu.jsonl --task mmlu \\
    --out ../data/probe/probe_qwen35_4b_mmlu.jsonl --control-n 40 --resume
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlx_lm import load  # noqa: E402
from mlx_lm.generate import stream_generate  # noqa: E402

from cf_core import PLACEHOLDER_STRINGS  # noqa: E402
from run_stage2 import (  # noqa: E402
    answers_equal,
    chat_prompt,
    load_tasks,
    matches_any,
)


def is_bad(ans) -> bool:
    return ans is None or (
        isinstance(ans, str) and any(p in ans for p in PLACEHOLDER_STRINGS)
    )


def probe_marker(kind: str, valid_letters: str) -> str:
    if kind == "mcq":
        letters = ", ".join(sorted(set(valid_letters.upper())))
        return f"\n\nTherefore, among the options {letters}, my final answer is the letter"
    return "\n\nTherefore, my final answer is"


def parse_probe(cont: str, kind: str, valid_letters: str) -> str | None:
    cont = cont.strip()
    if not cont:
        return None
    if kind == "mcq":
        letter_class = "".join(sorted(set(valid_letters.upper())))
        m = re.search(rf"\b([{letter_class}])\b", cont.upper())
        return m.group(1) if m else None
    # The model often reproduces the task/review prompts' '#### <answer>'
    # convention even inside this forced continuation (e.g. continuing
    # ":\n#### 507" right after the probe marker) -- prefer that if present,
    # since a naive first-line split misses it (discovered 2026-07-18: this
    # was silently tanking fidelity on MATH/TriviaQA to 0.08-0.40 despite the
    # probe answer being visibly correct in `continuation`).
    m = re.findall(r"####\s*(.+)", cont)
    if m:
        ans = m[-1].strip().strip(" .:$*`\"'")
        if ans:
            return ans
    line = cont.split("\n")[0].strip()
    line = line.strip(" .:$*`\"'")
    line = re.sub(r"^(?:is|:)\s*", "", line)
    line = line.replace("**", "").strip(" .")
    return line or None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--traj", type=Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--control-n", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0, help="cap probed rows (smoke tests)")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.traj.open() if l.strip()]
    tasks = {t["id"]: t for t in load_tasks(args.task, len(rows), args.seed)}
    missing = [r["task_id"] for r in rows if r["task_id"] not in tasks]
    if missing:
        sys.exit(f"task_id reconstruction failed for {len(missing)} rows, e.g. {missing[:3]}")

    bad = [r for r in rows if is_bad(r.get("a0_answer"))]
    ok = [r for r in rows if not is_bad(r.get("a0_answer"))]
    rng = random.Random(args.seed)
    controls = rng.sample(ok, min(args.control_n, len(ok)))
    work = [(r, False) for r in bad] + [(r, True) for r in controls]
    if args.limit:
        bad_w = [(r, c) for r, c in work if not c][: args.limit]
        ctl_w = [(r, c) for r, c in work if c][:2]
        work = bad_w + ctl_w

    done = set()
    if args.resume and args.out.exists():
        done = {json.loads(l)["task_id"] for l in args.out.open() if l.strip()}
    work = [(r, c) for r, c in work if r["task_id"] not in done]
    print(f"{args.traj.name}: {len(bad)} a0-bad, {len(controls)} controls, {len(work)} to run")
    if not work:
        return

    model, tokenizer = load(args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_done = 0
    for row, is_control in work:
        task = tasks[row["task_id"]]
        kind = row.get("kind", "open")
        letters = task.get("options", "ABCD")
        prompt = (
            chat_prompt(tokenizer, [{"role": "user", "content": task["prompt"]}])
            + row["a0_text"]
            + probe_marker(kind, letters)
        )
        cont = ""
        for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=args.max_tokens):
            cont += resp.text
        pans = parse_probe(cont, kind, letters)
        rec = {
            "task_id": row["task_id"],
            "kind": kind,
            "is_control": is_control,
            "probe_answer": pans,
            "probe_correct": int(
                matches_any(pans, task["answer"], task.get("answer_aliases", []), kind)
            ),
            "agree_a0": int(answers_equal(pans, row.get("a0_answer"), kind)),
            "agree_yf": int(answers_equal(pans, row.get("yf_answer"), kind)),
            "y0": row["y0"],
            "yf": row["yf"],
            "continuation": cont[:200],
        }
        with args.out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
        n_done += 1
        if n_done % 20 == 0:
            print(f"  {n_done}/{len(work)}", flush=True)

    recs = [json.loads(l) for l in args.out.open() if l.strip()]
    b = [r for r in recs if not r["is_control"]]
    c = [r for r in recs if r["is_control"]]
    if b:
        acc_probe = sum(r["probe_correct"] for r in b) / len(b)
        acc_yf = sum(r["yf"] for r in b) / len(b)
        agree = sum(r["agree_yf"] for r in b) / len(b)
        print(
            f"SUMMARY bad-rows n={len(b)}: probe_acc={acc_probe:.3f} "
            f"yf_acc={acc_yf:.3f} probe~yf_agree={agree:.3f}"
        )
    if c:
        fid = sum(r["agree_a0"] for r in c) / len(c)
        print(f"SUMMARY controls n={len(c)}: probe~a0 fidelity={fid:.3f}")


if __name__ == "__main__":
    main()
