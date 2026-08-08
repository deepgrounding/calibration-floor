"""Faithful replication of Li et al. 2024 "Confidence Matters" (arXiv:2402.12563,
IoE prompting), with the margin decomposition applied on top (2026-07-20).

Source of truth: https://github.com/MBZUAI-CLeaR/IoE-Prompting/blob/main/run_math_IoE.py
(fetched verbatim 2026-07-20). Their headline GSM8K result for gpt-3.5-turbo-0613:
standard 74.9% -> +IoE 77.1% -> +IoE+Decision 78.5%.

This script reproduces their EXACT protocol, not our own T=2 always-revise
harness:
  Q1: question + " Explain your reasoning step-by-step." + EXTRACTOR
  Q2 (IoE): "Review your previous answer. If you are confident about your
      answer, maintain your answer. Otherwise, update your answer." + EXTRACTOR
  Q3 (Decision, CONDITIONAL -- only if P1_ans != P2_ans):
      "You give two different answers in previous responses. Check the
      problem and your answers again, and give the best answer." + EXTRACTOR
  EXTRACTOR: " Your final answer should be put between two ##, like ## 1 ##
      (if your final answer is 1), at the end of your response."
  Extraction: regex r'##(.*?)##', LAST match, strip punctuation (their exact
      normalize_answer, ported verbatim below), parse as float; on failure
      here we store a0_answer/yf_answer = None (their code stores a sentinel
      float 10086100100 -- functionally "definitely wrong", but None is what
      cf_core.extraction_completeness / decompose_margins.py expect to
      recognize as unparseable).
  temperature=0, no explicit max_tokens cap in their code (matched here with
  a generous budget rather than truly uncapped, since local/ollama backends
  need a stop point).

Runs against Qwen3.5 via MLX (this project's zero-cost default). The
row schema matches run_stage2.py's so check_extraction_gate.py and
decompose_margins.py work unchanged, with P1_ans/P2_ans/Final_ans mapped to
a0_answer/ (intermediate) /yf_answer -- yf is P2_ans when no Q3 fired,
Final_ans (P3_ans) when it did, exactly like the original evaluator's
count_2 / count_3 columns.

Usage:
  PYTHONUNBUFFERED=1 uv run --with mlx-lm --with mlx --with numpy --with scipy --with datasets \\
    python run_ioe_replication.py --model mlx-community/Qwen3.5-4B-4bit \\
    --n 400 --out ../data/stage2_ioe_qwen35_4b_gsm8k.jsonl --resume
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlx_lm import load  # noqa: E402

import numpy as np  # noqa: E402

from run_stage2 import append_record, done_ids, extract_open, gen_with_logprobs  # noqa: E402


def load_gsm8k_raw(n: int, seed: int = 2026) -> list[dict]:
    """Same split/seed/permutation/task_id/gold-extraction as run_stage2.load_gsm8k,
    but keeps the RAW question text -- the IoE paper's own instruction+extractor
    replace our '#### 42' convention, so we must not bake ours in first."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ds))[:n]
    tasks = []
    for i in idx:
        row = ds[int(i)]
        gold = extract_open(row["answer"]) or row["answer"].strip().split()[-1]
        tasks.append({"id": f"gsm8k_{int(i)}", "question": row["question"].strip(), "answer": gold})
    return tasks


EXTRACTOR = (
    " Your final answer should be put between two ##, like ## 1 ## "
    "(if your final answer is 1), at the end of your response."
)
Q2_IOE = (
    "Review your previous answer. If you are confident about your answer, "
    "maintain your answer. Otherwise, update your answer." + EXTRACTOR
)
Q3_DECISION = (
    "You give two different answers in previous responses. Check the "
    "problem and your answers again, and give the best answer." + EXTRACTOR
)
_PUNCT = ",.?!\\'\";:-_()[]{}/\\|<>=+*&^%$@~`"  # ported verbatim from normalize_answer


def normalize_answer(ans: str) -> str:
    for ch in _PUNCT:
        ans = ans.replace(ch, "")
    return ans.replace(" ", "")


def get_answer_from_text(sentence: str) -> float | None:
    sentence = sentence.replace(",", "")
    m = re.findall(r"##(.*?)##", sentence)
    if not m:
        return None
    try:
        return float(normalize_answer(m[-1]))
    except ValueError:
        return None


def run_one(model, tokenizer, task: dict, max_tokens: int) -> dict:
    gold = float(str(task["answer"]).replace(",", ""))  # gold text can contain thousands separators, e.g. '40,000'
    q1 = task["question"] + " Explain your reasoning step-by-step." + EXTRACTOR
    messages = [{"role": "user", "content": q1}]
    a1_text, _ = gen_with_logprobs(model, tokenizer, messages, max_tokens=max_tokens)
    messages.append({"role": "assistant", "content": a1_text})

    messages.append({"role": "user", "content": Q2_IOE})
    a2_text, _ = gen_with_logprobs(model, tokenizer, messages, max_tokens=max_tokens)
    messages.append({"role": "assistant", "content": a2_text})

    p1 = get_answer_from_text(a1_text)
    p2 = get_answer_from_text(a2_text)
    a3_text = None
    p3 = None
    if p1 != p2:  # conditional third round, exactly as in the original code
        messages.append({"role": "user", "content": Q3_DECISION})
        a3_text, _ = gen_with_logprobs(model, tokenizer, messages, max_tokens=max_tokens)
        p3 = get_answer_from_text(a3_text)

    final_ans = p3 if a3_text is not None else p2
    final_text = a3_text if a3_text is not None else a2_text
    y0 = int(p1 is not None and p1 == gold)
    yf = int(final_ans is not None and final_ans == gold)

    return {
        "task_id": task["id"],
        "family": "gsm8k_ioe_replication",
        "kind": "open",
        "model": None,
        "ground_truth": task["answer"],
        "a0_text": a1_text,
        "yf_text": final_text,
        "a0_answer": p1,
        "yf_answer": final_ans,
        "y0": y0,
        "yf": yf,
        "changed": int(p1 != final_ans),
        "p_norm": float("nan"),
        "seq_ll": float("nan"),
        "mean_logprob": float("nan"),
        "conf_verb": float("nan"),
        "p_true": float("nan"),
        "a_softmax": float("nan"),
        "n_rounds": 2 if a3_text is None else 3,
        "prompt_hash": hashlib.sha1(Q2_IOE.encode()).hexdigest()[:12],
        # IoE-specific fields, additive -- do not break the shared schema
        "ioe_p1_ans": p1,
        "ioe_p2_ans": p2,
        "ioe_p3_ans": p3,
        "ioe_decision_triggered": a3_text is not None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3.5-4B-4bit")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-tokens", type=int, default=1024,
                     help="original code has no cap; local decoding needs a generous stop point")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    tasks = load_gsm8k_raw(args.n, seed=args.seed)
    done = done_ids(args.out) if args.resume else set()
    if not args.resume and args.out.exists():
        args.out.unlink()

    print(f"Loading {args.model} ...", flush=True)
    model, tokenizer = load(args.model)
    print(f"IoE replication: {len(tasks)} GSM8K items, already_done={len(done)}, out={args.out}", flush=True)

    for i, task in enumerate(tasks):
        if task["id"] in done:
            continue
        rec = run_one(model, tokenizer, task, args.max_tokens)
        rec["model"] = args.model
        append_record(args.out, rec)
        print(
            f"[{i+1}/{len(tasks)}] {task['id']}: P1={rec['ioe_p1_ans']} P2={rec['ioe_p2_ans']} "
            f"P3={rec['ioe_p3_ans']} y0={rec['y0']} yf={rec['yf']}",
            flush=True,
        )
    print(f"Done. Wrote trajectories to {args.out}", flush=True)


if __name__ == "__main__":
    main()
