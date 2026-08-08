"""Frontier/API family-check arm via OpenRouter (2026-07-20).

Same always-revise T=2 protocol as run_stage2.py / run_gemma_ollama.py,
against OpenRouter's OpenAI-compatible /chat/completions endpoint. Default
model is tencent/hy3:free (grabbed opportunistically before its OpenRouter
listing is retired -- see AGENT_HANDOFF.md). Writes rows in the identical
JSONL schema, so check_extraction_gate / decompose_margins / evaluate_offline
/ evaluate_holdout all work unchanged.

Signals: A (p_norm) and B (seq_ll) from response logprobs IF the backing
provider returns them (many free-tier OpenRouter routes do not -- the script
degrades gracefully to NaN signals rather than failing, since
decompose_margins.py only needs a0_answer/yf_answer/y0/yf). A' (P(True)) via
a 1-token logprobs probe when available, else NaN. No MCQ option-softmax, no
signal D.

Requires OPENROUTER_API_KEY in the environment.

Usage:
  OPENROUTER_API_KEY=... PYTHONUNBUFFERED=1 \\
  uv run --with mlx-lm --with mlx --with numpy --with scipy --with datasets \\
    python run_frontier_api.py --task mmlu --n 200 \\
    --out ../data/stage2_hy3_mmlu.jsonl --resume
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_stage2 import (  # noqa: E402
    CONF_VERB,
    P_TRUE_PROBE,
    REVIEW_OPEN,
    answers_equal,
    append_record,
    done_ids,
    extract_mcq,
    extract_open,
    load_tasks,
    matches_any,
    review_mcq_prompt,
)

API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "tencent/hy3:free"  # overridden by --model; module default kept for import-time reference


def api_chat(
    messages: list[dict],
    max_tokens: int,
    logprobs: bool = True,
    top_logprobs: int = 0,
    timeout: float = 180.0,
) -> dict:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY not set in environment.")
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if logprobs:
        payload["logprobs"] = True
        if top_logprobs:
            payload["top_logprobs"] = top_logprobs
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "HTTP-Referer": "https://github.com/bamboodrift/recursive_self_improvement",
            "X-Title": "calibration-floor-manuscript",
        },
    )
    last_err = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:500]
            last_err = f"HTTP {e.code}: {body}"
            if e.code == 429:
                time.sleep(15 * (attempt + 1))
                continue
            if e.code >= 500:
                time.sleep(5 * (attempt + 1))
                continue
            raise RuntimeError(last_err)
        except Exception as e:  # noqa: BLE001 - retry once on any transport error
            last_err = str(e)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"OpenRouter request failed after retries: {last_err}")


def gen(messages: list[dict], max_tokens: int) -> tuple[str, dict]:
    d = api_chat(messages, max_tokens, logprobs=True)
    choice = (d.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content", "") or ""
    lp_content = ((choice.get("logprobs") or {}).get("content")) or []
    lps = [t["logprob"] for t in lp_content if t.get("logprob") is not None]
    mean_lp = sum(lps) / len(lps) if lps else float("nan")
    p_norm = math.exp(mean_lp) if lps else float("nan")
    return text, {"mean_lp": mean_lp, "seq_ll": mean_lp, "p_norm": p_norm}


def p_true(task_prompt: str, answer_text: str) -> float:
    d = api_chat(
        [
            {"role": "user", "content": task_prompt},
            {"role": "assistant", "content": answer_text},
            {"role": "user", "content": P_TRUE_PROBE},
        ],
        max_tokens=1,
        logprobs=True,
        top_logprobs=20,
    )
    choice = (d.get("choices") or [{}])[0]
    tops = (((choice.get("logprobs") or {}).get("content")) or [{}])
    tops = (tops[0].get("top_logprobs") or []) if tops else []
    p_yes = sum(math.exp(t["logprob"]) for t in tops if t["token"].strip().lower().startswith("yes"))
    p_no = sum(math.exp(t["logprob"]) for t in tops if t["token"].strip().lower().startswith("no"))
    return p_yes / (p_yes + p_no) if (p_yes + p_no) > 0 else float("nan")


def verbalized(task_prompt: str, answer_text: str) -> float:
    d = api_chat(
        [
            {"role": "user", "content": task_prompt},
            {"role": "assistant", "content": answer_text},
            {"role": "user", "content": CONF_VERB},
        ],
        max_tokens=8,
        logprobs=False,
    )
    choice = (d.get("choices") or [{}])[0]
    txt = (choice.get("message") or {}).get("content", "") or ""
    digits = "".join(c for c in txt if c.isdigit())
    return min(int(digits), 100) / 100 if digits else float("nan")


def run_one(task: dict, t_rounds: int, do_probes: bool) -> dict:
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
    if do_probes:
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
        "model": f"openrouter/{MODEL}",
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
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True,
                     choices=["gsm8k", "math", "mmlu", "arc", "triviaqa",
                              "commonsenseqa", "truthfulqa_mc1", "humaneval", "mbpp"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--t-rounds", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-probes", action="store_true")
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds between samples, be polite to the free tier")
    ap.add_argument("--model", default=MODEL, help="OpenRouter model slug, e.g. tencent/hy3:free")
    args = ap.parse_args()
    MODEL = args.model

    tasks = load_tasks(args.task, args.n, args.seed)
    done = done_ids(args.out) if args.resume else set()
    if not args.resume and args.out.exists():
        args.out.unlink()
    print(f"model={MODEL} task={args.task} tasks={len(tasks)} already_done={len(done)} out={args.out}", flush=True)

    for i, task in enumerate(tasks):
        if task["id"] in done:
            continue
        try:
            rec = run_one(task, args.t_rounds, do_probes=not args.no_probes)
        except Exception as e:  # noqa: BLE001
            print(f"[{i+1}/{len(tasks)}] {task['id']}: FAILED ({e}); skipping, resumable", flush=True)
            time.sleep(5)
            continue
        append_record(args.out, rec)
        print(
            f"[{i+1}/{len(tasks)}] {task['id']}: y0={rec['y0']} -> yf={rec['yf']} "
            f"changed={rec['changed']} p_norm={rec['p_norm']}",
            flush=True,
        )
        if args.sleep:
            time.sleep(args.sleep)
    print(f"Done. Wrote trajectories to {args.out}", flush=True)


if __name__ == "__main__":
    main()
