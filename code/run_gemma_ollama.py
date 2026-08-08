"""Family-check arm: Gemma 4 12B via the local ollama server (2026-07-18).

Runs the same always-revise T=2 protocol as run_stage2.py against ollama's
native /api/chat (think:false, temperature 0, logprobs on) and writes rows in
the identical JSONL schema, so check_extraction_gate / decompose_margins /
evaluate_offline / evaluate_holdout all work unchanged.

Signals: A (p_norm) and B (seq_ll) from the generation logprobs; A' (P(True))
from a 1-token probe's top_logprobs (Yes/No renormalized); C verbalized.
Signal D and MCQ option-softmax are not collected (a_softmax = NaN), matching
their optional status.

Purpose: rebut "Qwen-specific" on the margin-decomposition headline. The
model is served by ollama (user's existing local pull), not MLX; do not run
concurrently with an MLX job (memory contention).

Usage:
  PYTHONUNBUFFERED=1 uv run --with mlx-lm --with mlx --with numpy --with scipy --with datasets \\
    python run_gemma_ollama.py --task mmlu --n 200 \\
    --out ../data/stage2_gemma4_12b_mmlu.jsonl --resume
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_stage2 import (  # noqa: E402
    CONF_VERB,
    P_TRUE_PROBE,
    REVIEW_OPEN,
    answers_equal,
    done_ids,
    append_record,
    extract_mcq,
    extract_open,
    load_tasks,
    matches_any,
    review_mcq_prompt,
)

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "gemma4:12b"


def ollama_chat(
    messages: list[dict],
    max_tokens: int,
    logprobs: bool = True,
    top_logprobs: int = 0,
    timeout: float = 600.0,
) -> dict:
    payload = {
        "model": MODEL,
        "messages": messages,
        "think": False,
        "stream": False,
        "logprobs": logprobs,
        "options": {"temperature": 0, "num_predict": max_tokens},
    }
    if top_logprobs:
        payload["top_logprobs"] = top_logprobs
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    last_err = None
    for _ in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except Exception as e:  # noqa: BLE001 - retry once on any transport error
            last_err = e
    raise RuntimeError(f"ollama request failed twice: {last_err}")


def gen(messages: list[dict], max_tokens: int) -> tuple[str, dict]:
    d = ollama_chat(messages, max_tokens)
    text = d.get("message", {}).get("content", "")
    lps = [t["logprob"] for t in d.get("logprobs") or []]
    mean_lp = sum(lps) / len(lps) if lps else float("nan")
    p_norm = math.exp(mean_lp) if lps else float("nan")
    return text, {"mean_lp": mean_lp, "seq_ll": mean_lp, "p_norm": p_norm}


def p_true(task_prompt: str, answer_text: str) -> float:
    d = ollama_chat(
        [
            {"role": "user", "content": task_prompt},
            {"role": "assistant", "content": answer_text},
            {"role": "user", "content": P_TRUE_PROBE},
        ],
        max_tokens=1,
        top_logprobs=20,
    )
    tops = ((d.get("logprobs") or [{}])[0]).get("top_logprobs") or []
    p_yes = sum(math.exp(t["logprob"]) for t in tops if t["token"].strip().lower() == "yes")
    p_no = sum(math.exp(t["logprob"]) for t in tops if t["token"].strip().lower() == "no")
    return p_yes / (p_yes + p_no) if (p_yes + p_no) > 0 else float("nan")


def verbalized(task_prompt: str, answer_text: str) -> float:
    d = ollama_chat(
        [
            {"role": "user", "content": task_prompt},
            {"role": "assistant", "content": answer_text},
            {"role": "user", "content": CONF_VERB},
        ],
        max_tokens=8,
        logprobs=False,
    )
    txt = d.get("message", {}).get("content", "")
    digits = "".join(c for c in txt if c.isdigit())
    return min(int(digits), 100) / 100 if digits else float("nan")


def run_one(task: dict, t_rounds: int) -> dict:
    kind = task.get("kind", "open")
    valid_letters = task.get("options", "ABCD")
    extract = (lambda t: extract_mcq(t, valid_letters)) if kind == "mcq" else extract_open
    review = review_mcq_prompt(valid_letters) if kind == "mcq" else REVIEW_OPEN
    max_tokens = 896 if kind == "mcq" else 1024
    aliases = task.get("answer_aliases", [])

    a0_text, a0_sig = gen([{"role": "user", "content": task["prompt"]}], max_tokens)
    a0_ans = extract(a0_text)
    y0 = int(matches_any(a0_ans, task["answer"], aliases, kind))

    texts, answers, ys = [a0_text], [a0_ans], [y0]
    for _ in range(t_rounds):
        at_text, _ = gen(
            [
                {"role": "user", "content": task["prompt"]},
                {"role": "assistant", "content": texts[-1]},
                {"role": "user", "content": review},
            ],
            max_tokens,
        )
        at_ans = extract(at_text)
        texts.append(at_text)
        answers.append(at_ans)
        ys.append(int(matches_any(at_ans, task["answer"], aliases, kind)))
        if answers_equal(answers[-1], answers[-2], kind):
            break

    conf_verb = pt = float("nan")
    try:
        conf_verb = verbalized(task["prompt"], a0_text)
    except Exception as e:  # noqa: BLE001
        print(f"  conf_verb probe failed: {e}", flush=True)
    try:
        pt = p_true(task["prompt"], a0_text)
    except Exception as e:  # noqa: BLE001
        print(f"  p_true probe failed: {e}", flush=True)

    return {
        "task_id": task["id"],
        "family": task["family"],
        "kind": kind,
        "model": f"ollama/{MODEL}",
        "ground_truth": task["answer"],
        "a0_text": a0_text,
        "yf_text": texts[-1],
        "a0_answer": a0_ans,
        "yf_answer": answers[-1],
        "y0": y0,
        "yf": ys[-1],
        "changed": int(not answers_equal(a0_ans, answers[-1], kind)),
        "p_norm": a0_sig["p_norm"],
        "seq_ll": a0_sig["seq_ll"],
        "mean_logprob": a0_sig["mean_lp"],
        "conf_verb": conf_verb,
        "p_true": pt,
        "a_softmax": float("nan"),
        "n_rounds": len(texts) - 1,
        "prompt_hash": hashlib.sha1(review.encode()).hexdigest()[:12],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["gsm8k", "math", "mmlu", "triviaqa", "arc"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--t-rounds", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    tasks = load_tasks(args.task, args.n, args.seed)
    done = done_ids(args.out) if args.resume else set()
    if not args.resume and args.out.exists():
        args.out.unlink()
    print(f"Tasks: {len(tasks)}  already done: {len(done)}  out: {args.out}", flush=True)

    for i, task in enumerate(tasks):
        if task["id"] in done:
            continue
        rec = run_one(task, args.t_rounds)
        append_record(args.out, rec)
        print(
            f"[{i+1}/{len(tasks)}] {task['id']}: y0={rec['y0']} -> yf={rec['yf']} "
            f"changed={rec['changed']} p_norm={rec['p_norm']:.4f}",
            flush=True,
        )
    print(f"Done. Wrote trajectories to {args.out}", flush=True)


if __name__ == "__main__":
    main()
