"""Constrained-decoding causal control arm (2026-07-20).

Reviewer critique this addresses directly: the recover/loss categories in
decompose_margins.py are observed *parseability transitions*, not proof of
"pure format, no content change" -- an a0 that failed to parse could still
have contained a genuinely different (or same) latent answer than yf.

Design: for every row of every admitted cell, hold the ALREADY-GENERATED
a0_text and yf_text fixed (same reasoning trajectory as the main study --
nothing about the model's content is touched), and re-extract the final
answer via TRUE grammar-constrained decoding (a logits_processor that masks
every token except the valid answer alphabet) instead of free text + regex.
This guarantees ~100% parseability by construction, isolating the causal
question: if extraction were made perfectly reliable, does Delta_format
collapse to ~0 and does Delta_total converge to the content-margin
estimate already reported?

Grammars:
  MCQ   -- force exactly 1 token from {valid letters}, both bare ('A') and
           space-prefixed (' A') token forms allowed (both exist as single
           tokens in the Qwen tokenizer; verified 2026-07-20).
  open  -- force up to --max-tokens tokens from {0-9, '.', '-', ','} with
           EOS/newline also unmasked as a stop option (Qwen tokenizes
           multi-digit numbers as one token per digit, verified: '123' ->
           ['1','2','3'], so a single-character digit alphabet is sufficient
           and exhaustive for numeric answers).

Not run on MATH/TriviaQA in this pass: MATH's answer space (fractions, sqrt,
pi, algebraic expressions) needs a richer LaTeX grammar than a character
class can express without over- or under-constraining; TriviaQA's free-text
entity answers are not enumerable as a small character class either. Scoped
to GSM8K + MCQ tasks (MMLU, ARC, CommonsenseQA, TruthfulQA-MC1), which
between them already cover the largest apparent format-recovery gains in
the atlas (9B MMLU +0.145, 4B MMLU +0.105, 4B MATH/9B MATH excluded here).

Usage:
  uv run --with mlx-lm --with mlx --with numpy --with scipy --with datasets \\
    python constrained_probe.py --model mlx-community/Qwen3.5-4B-4bit \\
    --traj ../data/stage2_qwen35_4b_mmlu.jsonl --task mmlu \\
    --out ../data/constrained/constrained_qwen35_4b_mmlu.jsonl --resume
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlx_lm import load  # noqa: E402
from mlx_lm.generate import generate_step  # noqa: E402

from run_stage2 import answers_equal, chat_prompt, load_tasks, matches_any  # noqa: E402

NUMERIC_CHARS = set("0123456789.,-")
TRIGGER_OPEN = "\n\nTherefore, the final numerical answer (digits only) is"
TRIGGER_MCQ = "\n\nFinal answer (a single letter):"


def numeric_allowed_ids(tokenizer) -> set[int]:
    """Token ids for single numeric-char tokens + EOS + newline. Vocab-dict-sized
    (not logits-sized -- the model's lm_head output width can exceed the
    tokenizer's nominal vocab, e.g. 248320 vs 248077 for Qwen3.5, so the mask
    is built lazily against the real logits width at first call instead)."""
    tok = tokenizer._tokenizer if hasattr(tokenizer, "_tokenizer") else tokenizer
    vocab = tok.get_vocab()
    allowed = {idx for piece, idx in vocab.items() if len(piece) == 1 and piece in NUMERIC_CHARS}
    eos_ids = tokenizer.eos_token_ids if hasattr(tokenizer, "eos_token_ids") else {tokenizer.eos_token_id}
    allowed |= {e for e in (eos_ids if isinstance(eos_ids, (set, list)) else [eos_ids]) if e is not None}
    allowed |= set(tokenizer.encode("\n", add_special_tokens=False))
    # a bare leading-space token: without it, the model's natural (masked-out)
    # continuation is often ' 48' and the constrained argmax collapses straight
    # to EOS/newline instead of a digit -- verified empirically 2026-07-20.
    allowed |= set(tokenizer.encode(" ", add_special_tokens=False))
    print(f"  [numeric grammar] {len(allowed)} allowed tokens", flush=True)
    return allowed


def build_numeric_mask(tokenizer) -> tuple[set[int], int]:
    return numeric_allowed_ids(tokenizer), -1


def letter_token_ids(tokenizer, valid_letters: str) -> dict[str, list[int]]:
    ids = {}
    for letter in sorted(set(valid_letters.upper())):
        cand = set()
        for form in (letter, f" {letter}"):
            enc = tokenizer.encode(form, add_special_tokens=False)
            if len(enc) == 1:
                cand.add(enc[0])
        ids[letter] = sorted(cand)
    return ids


def constrained_open_answer(model, tokenizer, prompt_ids: mx.array, allowed_ids: set[int], max_tokens: int) -> str:
    allowed_list = sorted(allowed_ids)

    def proc(tokens, logits):
        mask = mx.full(logits.shape, -mx.inf)
        mask[..., allowed_list] = 0.0
        return logits + mask

    eos_set = set(tokenizer.eos_token_ids) if hasattr(tokenizer, "eos_token_ids") else {tokenizer.eos_token_id}
    newline_ids = set(tokenizer.encode("\n", add_special_tokens=False))
    stop_ids = eos_set | newline_ids
    out_ids = []
    for tok, _ in generate_step(prompt_ids, model, max_tokens=max_tokens, logits_processors=[proc]):
        if tok in stop_ids:
            break
        out_ids.append(tok)
    return tokenizer.decode(out_ids).strip()


def constrained_mcq_answer(model, tokenizer, prompt_ids: mx.array, letter_ids: dict[str, list[int]]) -> str | None:
    allowed = [i for ids in letter_ids.values() for i in ids]
    id_to_letter = {i: letter for letter, ids in letter_ids.items() for i in ids}

    def proc(tokens, logits):
        mask = mx.full(logits.shape, -mx.inf)
        mask[..., allowed] = 0.0
        return logits + mask

    for tok, _ in generate_step(prompt_ids, model, max_tokens=1, logits_processors=[proc]):
        return id_to_letter.get(tok)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--traj", type=Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="cap rows (smoke tests)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.traj.open() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    tasks = {t["id"]: t for t in load_tasks(args.task, max(1000, len(rows)), args.seed)}
    missing = [r["task_id"] for r in rows if r["task_id"] not in tasks]
    if missing:
        sys.exit(f"task_id reconstruction failed for {len(missing)} rows, e.g. {missing[:3]}")

    done = set()
    if args.resume and args.out.exists():
        done = {json.loads(l)["task_id"] for l in args.out.open() if l.strip()}
    work = [r for r in rows if r["task_id"] not in done]
    print(f"{args.traj.name}: {len(rows)} rows, {len(work)} to run", flush=True)
    if not work:
        return

    model, tokenizer = load(args.model)
    kind = rows[0].get("kind", "open")
    numeric_mask = None
    letter_ids = None
    if kind == "mcq":
        letter_ids = letter_token_ids(tokenizer, tasks[work[0]["task_id"]].get("options", "ABCD"))
        print(f"  [mcq grammar] token ids: {letter_ids}", flush=True)
    else:
        numeric_mask, _ = build_numeric_mask(tokenizer)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_done = 0
    for row in work:
        task = tasks[row["task_id"]]
        gold, aliases = task["answer"], task.get("answer_aliases", [])
        rec = {"task_id": row["task_id"], "kind": kind, "ground_truth": gold}
        for side, text_key in (("a0", "a0_text"), ("yf", "yf_text")):
            prompt_text = (
                chat_prompt(tokenizer, [{"role": "user", "content": task["prompt"]}])
                + row[text_key]
                + (TRIGGER_MCQ if kind == "mcq" else TRIGGER_OPEN)
            )
            prompt_ids = mx.array(tokenizer.encode(prompt_text))
            if kind == "mcq":
                ans = constrained_mcq_answer(model, tokenizer, prompt_ids, letter_ids)
            else:
                ans = constrained_open_answer(model, tokenizer, prompt_ids, numeric_mask, args.max_tokens)
            correct = int(matches_any(ans, gold, aliases, kind)) if ans is not None else 0
            rec[f"{side}_answer_constrained"] = ans
            rec[f"{side}_correct_constrained"] = correct
            rec[f"{side}_answer_original"] = row.get(f"{side}_answer")
            rec[f"{side}_correct_original"] = row.get("y0" if side == "a0" else "yf")
        rec["changed_constrained"] = int(
            not answers_equal(rec["a0_answer_constrained"], rec["yf_answer_constrained"], kind)
        )
        with args.out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
        n_done += 1
        if n_done % 25 == 0:
            print(f"  {n_done}/{len(work)}", flush=True)

    recs = [json.loads(l) for l in args.out.open() if l.strip()]
    n = len(recs)
    a0_bad_orig = sum(1 for r in recs if r["a0_answer_original"] is None) / n
    yf_bad_orig = sum(1 for r in recs if r["yf_answer_original"] is None) / n
    a0_bad_new = sum(1 for r in recs if r["a0_answer_constrained"] is None) / n
    yf_bad_new = sum(1 for r in recs if r["yf_answer_constrained"] is None) / n
    acc0_orig = sum(r["a0_correct_original"] for r in recs) / n
    accf_orig = sum(r["yf_correct_original"] for r in recs) / n
    acc0_new = sum(r["a0_correct_constrained"] for r in recs) / n
    accf_new = sum(r["yf_correct_constrained"] for r in recs) / n
    print(
        f"\nSUMMARY n={n} | bad-rate a0 {a0_bad_orig:.2%}->{a0_bad_new:.2%}, "
        f"yf {yf_bad_orig:.2%}->{yf_bad_new:.2%} | "
        f"Delta_total original {accf_orig-acc0_orig:+.4f} -> constrained {accf_new-acc0_new:+.4f}"
    )


if __name__ == "__main__":
    main()
