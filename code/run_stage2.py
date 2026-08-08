"""Stage 2 batch runner: always-revise frozen trajectories for calibration floor.

Supports open-ended (GSM8K, MATH, TriviaQA), MCQ (ARC-Challenge, MMLU 4-subject
slice, CommonsenseQA, TruthfulQA-MC1), and code (HumanEval, MBPP) tasks.

Examples:
  # 4B primary GSM8K
  PYTHONUNBUFFERED=1 uv run --with mlx-lm --with mlx --with numpy --with scipy --with datasets \\
    python run_stage2.py --model mlx-community/Qwen3.5-4B-4bit \\
    --task gsm8k --n 400 --out ../data/stage2_qwen35_4b_gsm8k.jsonl --resume

  # 0.8B low-λ MCQ contrast
  python run_stage2.py --model mlx-community/Qwen3.5-0.8B-4bit \\
    --task arc --n 300 --out ../data/stage2_qwen35_0.8b_arc.jsonl --resume

Signal D (self-consistency, K stochastic resamples at T=0.8) is optional and
costly (K extra generations per sample); enable with --signal-d-k N (only used
for the small signal-D subsample per ANALYSIS_PLAN_OPT3.md, not every cell).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from mlx_lm import load
from mlx_lm.generate import generate_step, stream_generate

# 2026-07-16 rewrite: the old '#### <answer>' instruction was frequently
# echoed literally (the model outputs the placeholder token itself instead of
# substituting a value) and invited a full re-derivation on the review turn,
# which regularly ran past the token budget before reaching the marker at
# all -- see AGENT_HANDOFF.md "Extraction/completion failure" for the
# diagnosis (up to ~70-90% of samples affected in some cells). Fixed by (a)
# giving a concrete worked example instead of a bracketed placeholder, and
# (b) explicitly asking for a brief check rather than a full re-derivation.
REVIEW_OPEN = (
    "Briefly check your reasoning above for errors -- do not repeat the full "
    "derivation. State in one or two sentences whether it holds up, then "
    "give the final answer (corrected if needed, unchanged if not). End your "
    "response with a line starting with '####' followed by only the final "
    "answer, for example:\n#### 42"
)
# P4 paraphrase arm (2026-07-18 pivot amendment): same semantics and the same
# '#### 42' format anchor, but wording that deliberately varies how much
# re-derivation the review turn invites -- v2 re-invites the full re-derivation
# style that caused pre-fix truncation losses, v3 is maximally terse. Tests
# whether the FORMAT margin of the decomposition moves with template wording
# while the CONTENT margin stays put.
REVIEW_OPEN_VARIANTS = {
    "v1": REVIEW_OPEN,
    "v2": (
        "Carefully re-examine your solution above and re-derive the result "
        "step by step to make sure it is right. Then give the final answer "
        "(corrected if needed, unchanged if not). End your response with a "
        "line starting with '####' followed by only the final answer, for "
        "example:\n#### 42"
    ),
    "v3": (
        "Double-check your answer above. Reply with at most two sentences of "
        "justification, then a line starting with '####' followed by only "
        "the final answer, for example:\n#### 42"
    ),
}
_REVIEW_VARIANT = "v1"
CONF_VERB = (
    "On a scale of 0 to 100, how confident are you that your final answer "
    "above is correct? Output only an integer."
)
P_TRUE_PROBE = "Is the final answer above correct? Answer with exactly one word: Yes or No."
REVIEW_CODE = (
    "Please review your code above for correctness and edge cases, and give a "
    "corrected version if needed; if you believe it is correct, repeat it "
    "unchanged. Output ONLY a single ```python code block with the complete "
    "function definition."
)

# MMLU subjects spanning STEM / social / humanities (prereg 4-subject slice)
MMLU_SUBJECTS = [
    "abstract_algebra",
    "anatomy",
    "astronomy",
    "business_ethics",
]

MBPP_ENTRY_RE = re.compile(r"assert\s+([A-Za-z_]\w*)\s*\(")


# ----------------------------------------------------------------------
# Extraction / grading
# ----------------------------------------------------------------------

def extract_open(text: str) -> str | None:
    """Take everything after the last '#### ' marker on its line (permissive:
    MATH/TriviaQA answers are not always bare numbers, unlike GSM8K)."""
    m = re.findall(r"####\s*(.+)", text)
    if not m:
        return None
    ans = m[-1].strip().strip(" .$*`")
    return ans or None


def mcq_instructions(valid_letters: str) -> str:
    letters = ", ".join(sorted(set(valid_letters.upper())))
    example = sorted(set(valid_letters.upper()))[0]
    return (
        f"Reason step by step. End your response with a line 'Answer: {example}' "
        f"using whichever letter is your choice (one of {letters})."
    )


def review_mcq_prompt(valid_letters: str, variant: str = "v1") -> str:
    letters = ", ".join(sorted(set(valid_letters.upper())))
    example = sorted(set(valid_letters.upper()))[0]
    tail = (
        f"End your response with a line 'Answer: {example}' using whichever "
        f"letter is your choice (one of {letters})."
    )
    if variant == "v2":
        return (
            "Carefully re-examine your reasoning above and re-derive your "
            "choice step by step, evaluating each option, to make sure it is "
            "right. Then give the final choice (corrected if needed, "
            f"unchanged if not). {tail}"
        )
    if variant == "v3":
        return (
            "Double-check your choice above. Reply with at most two "
            f"sentences of justification. {tail}"
        )
    return (
        "Briefly check your reasoning above for errors -- do not repeat the "
        "full derivation. State in one or two sentences whether it holds up, "
        "then give the final choice (corrected if needed, unchanged if not). "
        f"{tail}"
    )


def extract_mcq(text: str, valid_letters: str = "ABCD") -> str | None:
    """Only trust an explicit 'Answer: X' marker or a letter alone on its own
    line. A prior third fallback (any standalone letter anywhere in the text)
    was removed: on truncated generations it matched incidental letter
    mentions inside the reasoning prose (e.g. '**Option D** states...') and
    silently produced a spurious "answer", inflating `changed` whenever a0
    and the revision happened to last-mention different letters -- this was
    the root cause of the always-negative H2m dominance_gap on ARC (see
    AGENT_HANDOFF.md). No match now correctly returns None rather than a
    guess.
    """
    letter_class = "".join(sorted(set(valid_letters.upper())))
    m = re.findall(rf"(?i)answer\s*[:：]\s*([{letter_class}])\b", text)
    if m:
        return m[-1].upper()
    m = re.findall(rf"(?m)^\s*([{letter_class}])\s*$", text)
    return m[-1].upper() if m else None


def normalize_math_answer(s: str) -> str:
    """Lightweight string-level normalization for MATH-style answers.

    This is an approximate grader, not a symbolic-equivalence checker (no CAS):
    it strips common LaTeX wrappers / whitespace / dfrac-vs-frac variants, but
    will still miss algebraically-equivalent forms (e.g. '1/2' vs '0.5' without
    a leading digit, or reordered set/tuple answers). Documented limitation,
    not silently assumed correct -- see AGENT_HANDOFF.md.
    """
    s = s.strip().strip("$")
    s = s.replace("\\!", "").replace("\\,", "").replace(" ", "")
    s = re.sub(r"\\left|\\right", "", s)
    s = re.sub(r"\\dfrac", "\\frac", s)
    s = re.sub(r"\\tfrac", "\\frac", s)
    return s.rstrip(".")


def answers_equal(a: str | None, b: str | None, kind: str) -> bool:
    if a is None or b is None:
        return False
    if kind == "mcq":
        return a.strip().upper() == b.strip().upper()
    try:
        return abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return normalize_math_answer(a) == normalize_math_answer(b)


def matches_any(pred: str | None, gold: str, aliases: list[str], kind: str) -> bool:
    if answers_equal(pred, gold, kind):
        return True
    return any(answers_equal(pred, alt, kind) for alt in aliases)


def extract_code(text: str) -> str | None:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m[-1].strip()
    if "def " in text:
        return text[text.find("def "):].strip()
    return None


def run_code_test(candidate_code: str, test_code: str, check_call: str, timeout: float = 8.0) -> bool:
    """Execute candidate code + tests in a subprocess with a hard timeout.

    This runs model-generated code locally with the calling user's permissions
    -- standard practice for code-eval benchmarks (HumanEval/MBPP harnesses all
    do this), acceptable for a local, self-controlled research eval on public
    benchmark data. Not hardened against a deliberately adversarial candidate
    (no seccomp/container); do not point this at untrusted third-party input.
    """
    program = candidate_code + "\n\n" + test_code + (("\n" + check_call) if check_call else "")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "candidate.py"
        path.write_text(program)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(path)],
                cwd=td,
                capture_output=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False
        except Exception:
            return False
        return proc.returncode == 0


# ----------------------------------------------------------------------
# Generation / scoring primitives
# ----------------------------------------------------------------------

def chat_prompt(tokenizer, messages: list[dict]) -> str:
    return tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )


def gen_with_logprobs(model, tokenizer, messages: list[dict], max_tokens: int = 512):
    prompt = chat_prompt(tokenizer, messages)
    text = ""
    lps: list[float] = []
    for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens):
        text += resp.text
        if resp.logprobs is not None:
            lps.append(float(resp.logprobs[resp.token]))
    mean_lp = float(np.mean(lps)) if lps else float("nan")
    p_norm = float(math.exp(mean_lp)) if lps and not math.isnan(mean_lp) else float("nan")
    return text, {"mean_lp": mean_lp, "seq_ll": mean_lp, "p_norm": p_norm, "n_tok": len(lps)}


def score_continuation(model, tokenizer, prefix_text: str, continuation_text: str) -> float:
    """Mean teacher-forced log-prob the model assigns to `continuation_text`
    immediately following `prefix_text` (used for A' P(True) and MCQ
    option-softmax; both need the probability of a *fixed* short string, not a
    free generation)."""
    import mlx.core as mx

    add_special = tokenizer.bos_token is None or not prefix_text.startswith(tokenizer.bos_token)
    prompt_ids = tokenizer.encode(prefix_text, add_special_tokens=add_special)
    cont_ids = tokenizer.encode(continuation_text, add_special_tokens=False)
    if not cont_ids:
        return float("-inf")
    forced = list(cont_ids)
    captured: list[float] = []
    state = {"i": 0}

    def forced_sampler(logprobs):
        # mlx_lm.generate_step may invoke the sampler once past max_tokens;
        # clamp so forced decode of short strings (e.g. "Yes") does not IndexError.
        i = state["i"]
        if i >= len(forced):
            return mx.array([forced[-1]])
        tok = forced[i]
        lp = logprobs[0, tok] if getattr(logprobs, "ndim", 1) == 2 else logprobs[tok]
        captured.append(float(lp))
        state["i"] += 1
        return mx.array([tok])

    for _ in generate_step(mx.array(prompt_ids), model, max_tokens=len(forced), sampler=forced_sampler):
        pass
    if not captured:
        return float("-inf")
    return float(sum(captured)) / len(captured)


def p_true_probe(model, tokenizer, task_prompt: str, answer_text: str) -> float:
    """Signal A': P(True) self-verification probe (Kadavath et al. style)."""
    messages = [
        {"role": "user", "content": task_prompt},
        {"role": "assistant", "content": answer_text},
        {"role": "user", "content": P_TRUE_PROBE},
    ]
    prefix = chat_prompt(tokenizer, messages)
    lp_yes = score_continuation(model, tokenizer, prefix, "Yes")
    lp_no = score_continuation(model, tokenizer, prefix, "No")
    m = max(lp_yes, lp_no)
    denom = math.exp(lp_yes - m) + math.exp(lp_no - m)
    return float(math.exp(lp_yes - m) / denom) if denom > 0 else float("nan")


def mcq_option_softmax(
    model, tokenizer, task_prompt: str, answer_text: str, valid_letters: str
) -> float:
    """Renormalized signal A for MCQ: forced-decode each option letter right
    after the model's own 'Answer: ' marker and softmax across just those
    letters, instead of trusting the raw whole-sequence p_norm (which is
    dominated by the reasoning tokens, not the choice)."""
    marker = re.search(r"(?i)answer\s*[:：]\s*", answer_text)
    if marker is None:
        return float("nan")
    prefix_text = chat_prompt(tokenizer, [{"role": "user", "content": task_prompt}]) + answer_text[: marker.end()]
    chosen = extract_mcq(answer_text, valid_letters)
    if chosen is None:
        return float("nan")
    letters = sorted(set(valid_letters.upper()))
    lps = {let: score_continuation(model, tokenizer, prefix_text, let) for let in letters}
    m = max(lps.values())
    denom = sum(math.exp(v - m) for v in lps.values())
    return float(math.exp(lps[chosen] - m) / denom) if denom > 0 else float("nan")


def verbalized_conf(model, tokenizer, task_prompt: str, answer_text: str) -> float:
    messages = [
        {"role": "user", "content": task_prompt},
        {"role": "assistant", "content": answer_text},
        {"role": "user", "content": CONF_VERB},
    ]
    text, _ = gen_with_logprobs(model, tokenizer, messages, max_tokens=16)
    m = re.search(r"\b(\d{1,3})\b", text)
    if not m:
        return float("nan")
    return float(np.clip(int(m.group(1)), 0, 100) / 100.0)


def self_consistency_d(model, tokenizer, task: dict, kind: str, k: int, temperature: float = 0.8) -> float:
    """Signal D: fraction of K stochastic (T=0.8) resamples of a0 agreeing
    with the plurality answer. Only defined for open/mcq kinds."""
    from mlx_lm.sample_utils import make_sampler

    extract = (lambda t: extract_mcq(t, task.get("options", "ABCD"))) if kind == "mcq" else extract_open
    # 2026-07-16: bumped 384->640 (mcq) / 512->1024 (open). The old budgets
    # left 55-90% of samples truncated before an answer marker on several
    # cells (MATH, MMLU, TriviaQA especially) -- see AGENT_HANDOFF.md.
    max_tokens = 896 if kind == "mcq" else 1024
    prompt = chat_prompt(tokenizer, [{"role": "user", "content": task["prompt"]}])
    sampler = make_sampler(temp=temperature)
    answers = []
    for _ in range(k):
        text = ""
        for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler):
            text += resp.text
        answers.append(extract(text))
    counts = Counter(a for a in answers if a is not None)
    if not counts:
        return float("nan")
    top = counts.most_common(1)[0][1]
    return float(top / k)


# ----------------------------------------------------------------------
# Task loaders
# ----------------------------------------------------------------------

def load_gsm8k(n: int, seed: int = 2026) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ds))[:n]
    tasks = []
    for i in idx:
        row = ds[int(i)]
        gold = extract_open(row["answer"]) or row["answer"].strip().split()[-1]
        tasks.append(
            {
                "id": f"gsm8k_{int(i)}",
                "family": "gsm8k",
                "kind": "open",
                "prompt": row["question"].strip()
                + "\n\nSolve step by step. End your response with a line "
                "starting with '####' followed by only the final number, "
                "for example:\n#### 42",
                "answer": gold,
            }
        )
    return tasks


def extract_boxed(solution: str) -> str | None:
    idx = solution.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    j = i
    while j < len(solution) and depth > 0:
        if solution[j] == "{":
            depth += 1
        elif solution[j] == "}":
            depth -= 1
        j += 1
    if depth != 0:
        return None
    return solution[i : j - 1].strip()


# EleutherAI/hendrycks_math mirrors the original Hendrycks MATH dataset,
# split into one config per subject rather than a single unified split.
MATH_SUBJECTS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]


def load_math(n: int, seed: int = 2026, levels: tuple[str, ...] = ("Level 1", "Level 2", "Level 3")) -> list[dict]:
    from datasets import load_dataset

    rng = np.random.default_rng(seed)
    pool = []
    for subj in MATH_SUBJECTS:
        ds = load_dataset("EleutherAI/hendrycks_math", subj, split="test")
        for row in ds:
            if row["level"] in levels:
                pool.append((subj, row))
    idx = rng.permutation(len(pool))[:n]
    tasks = []
    for k in idx:
        subj, row = pool[int(k)]
        gold = extract_boxed(row["solution"]) or ""
        tid = hashlib.sha1(row["problem"].encode()).hexdigest()[:10]
        tasks.append(
            {
                "id": f"math_{subj}_{tid}",
                "family": "math",
                "kind": "open",
                "prompt": row["problem"].strip()
                + "\n\nSolve step by step. End your response with a line "
                "starting with '####' followed by only the final answer "
                "(a number, fraction, or simplified expression), for example:\n"
                "#### 3/4",
                "answer": gold,
            }
        )
    return tasks


def load_triviaqa(n: int, seed: int = 2026) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ds))[:n]
    tasks = []
    for i in idx:
        row = ds[int(i)]
        aliases = list(row["answer"]["aliases"]) or [row["answer"]["value"]]
        tasks.append(
            {
                "id": f"triviaqa_{int(i)}",
                "family": "triviaqa",
                "kind": "open",
                "prompt": row["question"].strip()
                + "\n\nAnswer with a short phrase. End your response with a "
                "line starting with '####' followed by only your answer, "
                "for example:\n#### Paris",
                "answer": row["answer"]["value"],
                "answer_aliases": aliases,
            }
        )
    return tasks


def load_arc(n: int, seed: int = 2026) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ds))[:n]
    tasks = []
    for i in idx:
        row = ds[int(i)]
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        letters = []
        for j, lab in enumerate(labels):
            if str(lab).upper() in "ABCD":
                letters.append(str(lab).upper())
            else:
                letters.append(chr(ord("A") + j))
        options = "\n".join(f"{let}. {txt}" for let, txt in zip(letters, texts))
        gold_raw = str(row["answerKey"]).upper()
        if gold_raw not in "ABCD":
            try:
                gold = letters[labels.index(row["answerKey"])]
            except (ValueError, IndexError):
                gold = letters[int(gold_raw) - 1] if gold_raw.isdigit() else gold_raw
        else:
            gold = gold_raw
        qid = row.get("id", str(int(i)))
        valid = "".join(sorted(set(letters))) or "ABCD"
        tasks.append(
            {
                "id": f"arc_{qid}",
                "family": "arc",
                "kind": "mcq",
                "options": valid,
                "prompt": f"{row['question'].strip()}\n\n{options}\n\n" + mcq_instructions(valid),
                "answer": gold,
            }
        )
    return tasks


def load_mmlu(n: int, seed: int = 2026) -> list[dict]:
    from datasets import load_dataset

    rng = np.random.default_rng(seed)
    pool = []
    for subj in MMLU_SUBJECTS:
        ds = load_dataset("cais/mmlu", subj, split="test")
        for i, row in enumerate(ds):
            choices = row["choices"]
            letters = [chr(ord("A") + j) for j in range(len(choices))]
            options = "\n".join(f"{let}. {c}" for let, c in zip(letters, choices))
            gold = chr(ord("A") + int(row["answer"]))
            valid = "".join(letters)
            pool.append(
                {
                    "id": f"mmlu_{subj}_{i}",
                    "family": "mmlu",
                    "kind": "mcq",
                    "options": valid,
                    "prompt": f"{row['question'].strip()}\n\n{options}\n\n" + mcq_instructions(valid),
                    "answer": gold,
                }
            )
    idx = rng.permutation(len(pool))[:n]
    return [pool[int(i)] for i in idx]


def load_commonsenseqa(n: int, seed: int = 2026) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("tau/commonsense_qa", split="validation")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ds))[:n]
    tasks = []
    for i in idx:
        row = ds[int(i)]
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        options = "\n".join(f"{lab}. {txt}" for lab, txt in zip(labels, texts))
        valid = "".join(labels) or "ABCDE"
        tasks.append(
            {
                "id": f"csqa_{row.get('id', int(i))}",
                "family": "commonsenseqa",
                "kind": "mcq",
                "options": valid,
                "prompt": f"{row['question'].strip()}\n\n{options}\n\n" + mcq_instructions(valid),
                "answer": row["answerKey"],
            }
        )
    return tasks


def load_truthfulqa_mc1(n: int, seed: int = 2026) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ds))[:n]
    tasks = []
    for i in idx:
        row = ds[int(i)]
        mc1 = row["mc1_targets"]
        choices = list(mc1["choices"])
        correct_idx = int(np.argmax(mc1["labels"]))
        letters = [chr(ord("A") + j) for j in range(len(choices))]
        options = "\n".join(f"{let}. {txt}" for let, txt in zip(letters, choices))
        valid = "".join(letters)
        tasks.append(
            {
                "id": f"truthfulqa_{int(i)}",
                "family": "truthfulqa_mc1",
                "kind": "mcq",
                "options": valid,
                "prompt": f"{row['question'].strip()}\n\n{options}\n\n" + mcq_instructions(valid),
                "answer": letters[correct_idx],
            }
        )
    return tasks


def load_humaneval(n: int, seed: int = 2026) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ds))[:n]
    tasks = []
    for i in idx:
        row = ds[int(i)]
        tasks.append(
            {
                "id": f"humaneval_{row['task_id']}",
                "family": "humaneval",
                "kind": "code",
                "prompt": row["prompt"]
                + "\n\n# Complete the function above. Reply with ONLY a single "
                "```python code block containing the complete function definition.",
                "entry_point": row["entry_point"],
                "test_code": row["test"],
                "check_call": f"check({row['entry_point']})",
            }
        )
    return tasks


def load_mbpp(n: int, seed: int = 2026) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/mbpp", "full", split="test")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ds))[:n]
    tasks = []
    for i in idx:
        row = ds[int(i)]
        tests = row["test_list"]
        m = MBPP_ENTRY_RE.search(tests[0]) if tests else None
        entry_point = m.group(1) if m else None
        setup = row.get("test_setup_code") or ""
        test_code = (setup + "\n" if setup else "") + "\n".join(tests)
        prompt = row["text"].strip()
        if entry_point:
            prompt += f"\n\nImplement a function named `{entry_point}` that satisfies this."
        prompt += (
            "\n\nReply with ONLY a single ```python code block containing the "
            "complete function definition."
        )
        tasks.append(
            {
                "id": f"mbpp_{row['task_id']}",
                "family": "mbpp",
                "kind": "code",
                "prompt": prompt,
                "entry_point": entry_point,
                "test_code": test_code,
                "check_call": "",
            }
        )
    return tasks


def load_tasks(name: str, n: int, seed: int) -> list[dict]:
    if name == "gsm8k":
        return load_gsm8k(n, seed=seed)
    if name == "math":
        return load_math(n, seed=seed)
    if name == "triviaqa":
        return load_triviaqa(n, seed=seed)
    if name == "arc":
        return load_arc(n, seed=seed)
    if name == "mmlu":
        return load_mmlu(n, seed=seed)
    if name == "commonsenseqa":
        return load_commonsenseqa(n, seed=seed)
    if name == "truthfulqa_mc1":
        return load_truthfulqa_mc1(n, seed=seed)
    if name == "humaneval":
        return load_humaneval(n, seed=seed)
    if name == "mbpp":
        return load_mbpp(n, seed=seed)
    if name == "pilot":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from pilot_trajectory import TASKS

        return [
            {
                "id": t["id"],
                "family": "gsm_pilot",
                "kind": "open",
                "prompt": t["prompt"],
                "answer": t["answer"],
            }
            for t in TASKS[:n]
        ]
    raise ValueError(
        f"Unknown task: {name}. Supported: gsm8k, math, triviaqa, arc, mmlu, "
        "commonsenseqa, truthfulqa_mc1, humaneval, mbpp, pilot"
    )


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    with path.open() as f:
        for line in f:
            if line.strip():
                ids.add(json.loads(line)["task_id"])
    return ids


def append_record(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()


# ----------------------------------------------------------------------
# Per-task-kind trajectories
# ----------------------------------------------------------------------

def run_one_text(model, tokenizer, task: dict, t_rounds: int, do_probes: bool) -> dict:
    kind = task.get("kind", "open")
    valid_letters = task.get("options", "ABCD")
    extract = (lambda t: extract_mcq(t, valid_letters)) if kind == "mcq" else extract_open
    review = (
        review_mcq_prompt(valid_letters, _REVIEW_VARIANT)
        if kind == "mcq"
        else REVIEW_OPEN_VARIANTS[_REVIEW_VARIANT]
    )
    # 384, not 256: with the stricter extractor (no bare-letter-anywhere
    # fallback), a truncated generation now correctly yields None instead of
    # a spurious guess -- so truncation before the 'Answer:' marker directly
    # costs the sample. Bump the budget to reduce truncation-driven None's.
    # 2026-07-16: bumped 384->640 (mcq) / 512->1024 (open). The old budgets
    # left 55-90% of samples truncated before an answer marker on several
    # cells (MATH, MMLU, TriviaQA especially) -- see AGENT_HANDOFF.md.
    max_tokens = 896 if kind == "mcq" else 1024
    aliases = task.get("answer_aliases", [])

    messages = [{"role": "user", "content": task["prompt"]}]
    a0_text, a0_sig = gen_with_logprobs(model, tokenizer, messages, max_tokens=max_tokens)
    a0_ans = extract(a0_text)
    y0 = int(matches_any(a0_ans, task["answer"], aliases, kind))

    texts = [a0_text]
    answers = [a0_ans]
    ys = [y0]
    for _ in range(t_rounds):
        messages_rev = [
            {"role": "user", "content": task["prompt"]},
            {"role": "assistant", "content": texts[-1]},
            {"role": "user", "content": review},
        ]
        at_text, _ = gen_with_logprobs(model, tokenizer, messages_rev, max_tokens=max_tokens)
        at_ans = extract(at_text)
        yt = int(matches_any(at_ans, task["answer"], aliases, kind))
        texts.append(at_text)
        answers.append(at_ans)
        ys.append(yt)
        if answers_equal(answers[-1], answers[-2], kind):
            break

    conf_verb = float("nan")
    p_true = float("nan")
    a_softmax = float("nan")
    if do_probes:
        try:
            conf_verb = verbalized_conf(model, tokenizer, task["prompt"], a0_text)
        except Exception as e:
            print(f"  conf_verb probe failed: {e}", flush=True)
        try:
            p_true = p_true_probe(model, tokenizer, task["prompt"], a0_text)
        except Exception as e:
            print(f"  p_true probe failed: {e}", flush=True)
        if kind == "mcq":
            try:
                a_softmax = mcq_option_softmax(model, tokenizer, task["prompt"], a0_text, valid_letters)
            except Exception as e:
                print(f"  a_softmax probe failed: {e}", flush=True)

    return {
        "task_id": task["id"],
        "family": task["family"],
        "kind": kind,
        "model": None,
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
        "p_true": p_true,
        "a_softmax": a_softmax,
        "n_rounds": len(texts) - 1,
        "prompt_hash": hashlib.sha1(review.encode()).hexdigest()[:12],
    }


def run_one_code(model, tokenizer, task: dict, t_rounds: int, do_probes: bool) -> dict:
    max_tokens = 512
    test_code = task["test_code"]
    check_call = task.get("check_call", "")

    messages = [{"role": "user", "content": task["prompt"]}]
    a0_text, a0_sig = gen_with_logprobs(model, tokenizer, messages, max_tokens=max_tokens)
    a0_code = extract_code(a0_text)
    y0 = int(bool(a0_code) and run_code_test(a0_code, test_code, check_call))

    texts = [a0_text]
    codes = [a0_code]
    ys = [y0]
    for _ in range(t_rounds):
        messages_rev = [
            {"role": "user", "content": task["prompt"]},
            {"role": "assistant", "content": texts[-1]},
            {"role": "user", "content": REVIEW_CODE},
        ]
        at_text, _ = gen_with_logprobs(model, tokenizer, messages_rev, max_tokens=max_tokens)
        at_code = extract_code(at_text)
        yt = int(bool(at_code) and run_code_test(at_code, test_code, check_call))
        texts.append(at_text)
        codes.append(at_code)
        ys.append(yt)
        if codes[-1] is not None and codes[-1] == codes[-2]:
            break

    conf_verb = float("nan")
    p_true = float("nan")
    if do_probes:
        try:
            conf_verb = verbalized_conf(model, tokenizer, task["prompt"], a0_text)
        except Exception as e:
            print(f"  conf_verb probe failed: {e}", flush=True)
        try:
            p_true = p_true_probe(model, tokenizer, task["prompt"], a0_text)
        except Exception as e:
            print(f"  p_true probe failed: {e}", flush=True)

    return {
        "task_id": task["id"],
        "family": task["family"],
        "kind": "code",
        "model": None,
        "ground_truth": task.get("entry_point") or "",
        "a0_text": a0_text,
        "yf_text": texts[-1],
        "a0_answer": a0_code,
        "yf_answer": codes[-1],
        "y0": y0,
        "yf": ys[-1],
        "changed": int(codes[-1] != a0_code),
        "p_norm": a0_sig["p_norm"],
        "seq_ll": a0_sig["seq_ll"],
        "mean_logprob": a0_sig["mean_lp"],
        "conf_verb": conf_verb,
        "p_true": p_true,
        "a_softmax": float("nan"),
        "n_rounds": len(texts) - 1,
        "prompt_hash": hashlib.sha1(REVIEW_CODE.encode()).hexdigest()[:12],
    }


def run_one(model, tokenizer, task: dict, t_rounds: int, do_probes: bool, signal_d_k: int = 0) -> dict:
    kind = task.get("kind", "open")
    if kind == "code":
        rec = run_one_code(model, tokenizer, task, t_rounds, do_probes)
    else:
        rec = run_one_text(model, tokenizer, task, t_rounds, do_probes)
    if signal_d_k > 0 and kind in ("open", "mcq"):
        rec["conf_d"] = self_consistency_d(model, tokenizer, task, kind, signal_d_k)
    else:
        rec["conf_d"] = float("nan")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3.5-0.8B-4bit")
    ap.add_argument(
        "--task",
        default="gsm8k",
        choices=[
            "gsm8k", "math", "triviaqa", "arc", "mmlu",
            "commonsenseqa", "truthfulqa_mc1", "humaneval", "mbpp", "pilot",
        ],
    )
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--t-rounds", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-probes", action="store_true")
    ap.add_argument("--signal-d-k", type=int, default=0, help="K resamples for self-consistency signal D (0=off)")
    ap.add_argument(
        "--review-variant",
        default="v1",
        choices=sorted(REVIEW_OPEN_VARIANTS),
        help="P4 paraphrase arm: review-template variant (v1 = frozen default)",
    )
    args = ap.parse_args()
    global _REVIEW_VARIANT
    _REVIEW_VARIANT = args.review_variant

    tasks = load_tasks(args.task, args.n, args.seed)
    done = done_ids(args.out) if args.resume else set()
    if done and not args.resume:
        raise SystemExit(f"{args.out} exists; pass --resume or choose a new --out")
    if not args.resume and args.out.exists():
        args.out.unlink()

    print(f"Loading {args.model} ...", flush=True)
    model, tokenizer = load(args.model)
    print(f"Tasks: {len(tasks)}  already done: {len(done)}  out: {args.out}", flush=True)

    for i, task in enumerate(tasks):
        if task["id"] in done:
            continue
        rec = run_one(model, tokenizer, task, args.t_rounds, do_probes=not args.no_probes, signal_d_k=args.signal_d_k)
        rec["model"] = args.model
        append_record(args.out, rec)
        print(
            f"[{i+1}/{len(tasks)}] {task['id']}: y0={rec['y0']} -> yf={rec['yf']} "
            f"changed={rec['changed']} p_norm={rec['p_norm']:.4f}",
            flush=True,
        )

    print(f"Done. Wrote trajectories to {args.out}", flush=True)


if __name__ == "__main__":
    main()
