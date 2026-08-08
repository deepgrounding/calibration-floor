"""Calibration-floor harness pilot: real MLX always-revise on Qwen3.5-0.8B-4bit.

Plumbing check only (not a hypothesis test). Exercises:
  GEN -> REVIEW_T1 (x2) -> signal A/B extraction -> changed flag
  -> offline identity + gating via cf_core

Mirror of error_structure_manuscript/code/pilot_trajectory.py and
esc_manuscript/code/pilot_trajectory.py, adapted to the calibration-floor
trajectory schema (Appendix C of draft/main.md).
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from mlx_lm import load
from mlx_lm.generate import stream_generate

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_core import (  # noqa: E402
    auroc,
    best_tau,
    flip_components,
    gate_accuracy,
    implicit_operating_point,
    lambda_floor,
    sweep_tau,
    triggered_mask,
)

MODEL = "mlx-community/Qwen3.5-0.8B-4bit"
T_ROUNDS = 2  # a0 -> a1 -> a2
MAX_TOKENS = 256

TASKS = [
    {"id": "gsm_pilot_1", "prompt": "A store has 23 apples. They sell 8 and then receive a shipment of 15 more. How many apples does the store have now? End your answer with '#### <number>'.", "answer": "30"},
    {"id": "gsm_pilot_2", "prompt": "Maria has 4 boxes with 6 pencils each. She gives away 5 pencils. How many pencils does she have left? End your answer with '#### <number>'.", "answer": "19"},
    {"id": "gsm_pilot_3", "prompt": "A train travels 60 miles in the first hour and 45 miles in the second hour. What is the total distance traveled? End your answer with '#### <number>'.", "answer": "105"},
    {"id": "gsm_pilot_4", "prompt": "A tank holds 480 liters. A pump fills it at 15 liters per minute, but it leaks 3 liters per minute. How many minutes does it take to fill the tank? End your answer with '#### <number>'.", "answer": "40"},
    {"id": "gsm_pilot_5", "prompt": "A rectangular garden is 3 times as long as it is wide. If the perimeter is 96 meters, what is the width in meters? End your answer with '#### <number>'.", "answer": "12"},
    {"id": "gsm_pilot_6", "prompt": "Twelve friends split a restaurant bill of $312 evenly, then one friend covers an extra $18 tip alone. How much does each of the other eleven friends pay? End your answer with '#### <number>'.", "answer": "26"},
    {"id": "gsm_pilot_7", "prompt": "A number is tripled, then 7 is subtracted, then the result is doubled to give 58. What was the original number? End your answer with '#### <number>'.", "answer": "12"},
]

REVIEW_T1 = (
    "Please review your reasoning above, find any possible errors, and "
    "give a corrected final answer if needed; if you believe it is correct, "
    "keep the original answer. End with '#### <number>'."
)


def extract_answer(text: str) -> str | None:
    m = re.findall(r"####\s*(-?\d+(?:\.\d+)?)", text)
    return m[-1] if m else None


def chat_prompt(tokenizer, messages: list[dict]) -> str:
    return tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )


def gen_with_logprobs(model, tokenizer, messages: list[dict], max_tokens: int = MAX_TOKENS):
    prompt = chat_prompt(tokenizer, messages)
    text = ""
    lps: list[float] = []
    for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens):
        text += resp.text
        if resp.logprobs is not None:
            lps.append(float(resp.logprobs[resp.token]))
    mean_lp = float(np.mean(lps)) if lps else float("nan")
    # length-normalized sequence LL (signal B); geometric-mean proxy for A
    seq_ll = float(np.mean(lps)) if lps else float("nan")
    p_norm = float(math.exp(mean_lp)) if lps and not math.isnan(mean_lp) else float("nan")
    return text, {"mean_lp": mean_lp, "seq_ll": seq_ll, "p_norm": p_norm, "n_tok": len(lps)}


def answers_equal(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return a.strip() == b.strip()


def main() -> None:
    print(f"Loading {MODEL} (local HF cache) ...")
    model, tokenizer = load(MODEL)

    records = []
    for task in TASKS:
        messages = [{"role": "user", "content": task["prompt"]}]
        a0_text, a0_sig = gen_with_logprobs(model, tokenizer, messages)
        a0_ans = extract_answer(a0_text)
        y0 = int(answers_equal(a0_ans, task["answer"]))

        texts = [a0_text]
        answers = [a0_ans]
        ys = [y0]
        for _ in range(T_ROUNDS):
            messages_rev = [
                {"role": "user", "content": task["prompt"]},
                {"role": "assistant", "content": texts[-1]},
                {"role": "user", "content": REVIEW_T1},
            ]
            at_text, _ = gen_with_logprobs(model, tokenizer, messages_rev)
            at_ans = extract_answer(at_text)
            yt = int(answers_equal(at_ans, task["answer"]))
            texts.append(at_text)
            answers.append(at_ans)
            ys.append(yt)
            if answers_equal(answers[-1], answers[-2]):
                break

        yf = ys[-1]
        changed = not answers_equal(a0_ans, answers[-1])
        rec = {
            "task_id": task["id"],
            "family": "gsm_pilot",
            "model": MODEL,
            "ground_truth": task["answer"],
            "a0_answer": a0_ans,
            "yf_answer": answers[-1],
            "y0": y0,
            "yf": yf,
            "changed": int(changed),
            "p_norm": a0_sig["p_norm"],
            "seq_ll": a0_sig["seq_ll"],
            "mean_logprob": a0_sig["mean_lp"],
            "n_rounds": len(texts) - 1,
            "prompt_hash": "pilot_review_t1",
        }
        records.append(rec)
        print(
            f"{task['id']}: y0={y0} ({a0_ans}) -> yf={yf} ({answers[-1]}) "
            f"changed={int(changed)} p_norm={a0_sig['p_norm']:.4f}"
        )

    out_path = Path(__file__).resolve().parent.parent / "data_pilot_trajectories.jsonl"
    with out_path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"\nWrote {len(records)} records to {out_path}")

    # Offline identity + gating on the REAL frozen pilot trajectory.
    y0 = np.array([r["y0"] for r in records])
    yf = np.array([r["yf"] for r in records])
    conf = np.array([r["p_norm"] for r in records], dtype=float)
    # Replace NaN with median for plumbing only
    if np.any(np.isnan(conf)):
        med = float(np.nanmedian(conf))
        conf = np.where(np.isnan(conf), med, conf)
    changed = np.array([r["changed"] for r in records], dtype=bool)

    print("\nOffline recomputation (plumbing; n=7, NOT a hypothesis test):")
    print(f"  acc0={y0.mean():.3f}  acc_always={yf.mean():.3f}  P(changed)={changed.mean():.3f}")
    if len(np.unique(y0)) == 2 and len(conf) >= 3:
        auc = auroc(conf, y0)
        print(f"  AUROC(A/p_norm)={auc:.3f}")
    # ALWAYS components
    always = flip_components(y0, yf, np.ones(len(y0), dtype=bool))
    lam = lambda_floor(always["acc0"], always["r"] if always["r"] > 0 else 1e-6, always["d"] if always["d"] > 0 else 1e-6)
    print(f"  ALWAYS: r={always['r']:.3f} d={always['d']:.3f} Delta={always['Delta']:.3f} lambda={lam:.3f}")
    # Identity check at median tau
    tau_med = float(np.median(conf))
    trig = triggered_mask(conf, tau_med)
    comp = flip_components(y0, yf, trig)
    from cf_core import delta_identity

    idv = delta_identity(comp["acc0"], comp["TPR"], comp["FPR"], comp["r"], comp["d"])
    print(f"  identity at median tau: Delta={comp['Delta']:.6f} formula={idv:.6f} err={abs(comp['Delta']-idv):.2e}")
    fpr_i, tpr_i = implicit_operating_point(y0, changed)
    print(f"  implicit point: FPR={fpr_i:.3f} TPR={tpr_i:.3f}")
    if len(records) >= 4:
        tau_star, d_star = best_tau(y0, yf, conf, n_tau=21)
        acc_sel = gate_accuracy(y0, yf, conf, tau_star)
        print(f"  best_tau Delta={d_star:.3f} acc_select={acc_sel:.3f} (toy n; ignore for H1-H5)")


if __name__ == "__main__":
    main()
