# ANALYSIS_PLAN_OPT3.md — Calibration Floor (option 3)

Frozen with git tag `prereg-opt3-v2`. Analyses outside this list are exploratory
and reported in a separate section of the Stage 2 companion.

## Primary hypothesis family (BH-FDR 0.05 within family)

| ID | Estimand | Unit | Test | Gate before test |
|---|---|---|---|---|
| H1 | Floor criterion predicts holdout `I(max_τ Δ ≥ δ)` bidirectionally; LOO MAE of max Δ beats majority + acc₀-only baselines | (model × task) cell | exact binomial vs majority; paired bootstrap MAE | floor / rigidity / signal gates; r(τ)/d(τ) CV check |
| H2 | On floor-pass cells: `gain = acc_select − max(NEVER, ALWAYS) > 0` and regret rate < 50%; on floor-fail: TOST equivalence to max(NEVER, ALWAYS) within ±δ; beat random-gate | cell, item-paired | cluster bootstrap B=10⁴; Wilcoxon across cells; TOST | floor pass/fail label from H1 protocol |
| H2m | Fraction of cells with dominance gap > 0 > 0.5; Spearman(gain, gap) > 0 | cell | binomial; cluster-bootstrap Spearman CI | rigidity gate (extreme P(changed) reported separately) |
| H3 | Within-cell AUROC: D ≥ {A, A′, C} > B; B one-sided below each of A/A′/C | cell | paired DeLong; Friedman + Nemenyi | signal non-degeneration gate for C |
| H4 | 4-bit vs 8-bit/bf16: |ΔAUROC| < 0.03 and gate-decision agreement > 90%; prompt paraphrase preserves sign(Δ(τ\*)); greedy vs T=0.7 preserves floor conclusion | paired cell | pre-registered tolerance | H4 subsample cells only |
| H5 | Best-signal AUROC and r rise with scale 0.8B→9B; floor-fail rate falls on MCQ/math | model size | Jonckheere–Terpstra / paired trend | floor-layer cells retained for H5 even if gated out of H1 |

Secondary (not multiplicity-controlled as primary): H1a mixed-effects AUROC partial effect; H2t quantile-τ transfer (≥60% gain retained); label-cost sensitivity of τ\* (dev n ∈ {50,100,200}).

## Pre-registered constants

```text
delta                  = 0.01
tau grid               = confidence quantiles {0.00, 0.05, ..., 1.00}
dev/holdout            = 50/50 per task, seed 2026
bootstrap seed         = 7
bootstrap B            = 10000
r/d CV switch          = if CV(r(τ)) or CV(d(τ)) > 0.3 on tau grid,
                         H1 uses fully τ-resolved exact identity (no constant-r/d floor)
regret target (H2)     = regret / (acc_oracle - max(NEVER, ALWAYS)) < 0.50
TOST margin (H2 fail)  = ± delta (= 0.01)
H2t retention          = ≥ 0.60 of gated gain
H4 AUROC tolerance     = 0.03
H4 gate agreement      = 0.90
```

## Cells (pre-registered)

```text
Primary 4B (Qwen3.5-4B, non-thinking, 4-bit):
  GSM8K, MATH-L1-3, HumanEval+MBPP, MMLU-4subj, ARC-Challenge,
  TriviaQA-short, CommonsenseQA (robust), TruthfulQA-MC1 (robust)
  n = 400 (main) / 200 (robust) ; T = 2 always-revise + probes

Scale 9B (Qwen3.5-9B, non-thinking, 4-bit):
  GSM8K, MATH-L1-3, HumanEval+MBPP, MMLU-4subj, TriviaQA-short
  n = 400

Floor 0.8B / 2B (Qwen3.5):
  GSM8K, MMLU-4subj, ARC-Challenge ; n = 300
  (retained for H5 even if floor/power gated out of H1)

Family Llama-3.2-3B-Instruct 4-bit:
  GSM8K, MATH-L1-3, HumanEval+MBPP, MMLU-4subj ; n = 300

H4 quantization: 4B-8bit × 2 tasks × 400; 4B-bf16 × 1 task × 300
H4 prompts: T1a/b/c × 4B × 2 tasks × 200
H4 decode: T=0.7 × 2 seeds × 2 tasks × 200 (4B)
H4 T2 strong template: 4B × 2 tasks × 200
Signal D (self-consistency K=6, T=0.8): {4B, 9B} × 3 tasks × 200
```

Analysis unit for H1/H2/H2m/H5: **(model × task) cell** (~30 after gates).
Slices (difficulty bins / subjects) are clustering units only, never independent data points.

## Admission gates (Week 1; freeze task subsets before main grid)

1. **Floor gate:** acc₀ ∈ [0.20, 0.85]; ≥ 60 wrong and ≥ 60 correct on *dev*. Fail → adjust difficulty stratum or mark "floor cell" (H5 only).
2. **Rigidity gate:** P(changed) ∈ [0.03, 0.97] under T1. Fail → escalate T2; still rigid → H2m degenerate point, keep in reports.
3. **Signal gate:** verbalized C zero variance → mark degenerate; exclude from H3 ranking; report degeneration-vs-scale curve.

## Holdout isolation protocol

```text
1. Generate always-revise trajectories for all samples.
2. Immediately after scoring, split by seed 2026 into dev/holdout.
3. Encrypt holdout y and Delta-related fields (Fernet; key in sealed note
   written at prereg tag time, not opened until τ* frozen).
4. Select τ* on DEV ONLY (maximize Delta_dev per (cell, signal)).
5. Decrypt holdout; evaluate once; no re-tuning.
```

Pilot runs (plumbing) do **not** use the encrypted holdout protocol; they are
explicitly excluded from H1–H5.

## Offline evaluation machine (zero extra generation)

From each frozen trajectory JSONL, compute exactly once:

```text
NEVER / ALWAYS / selective(S, τ) for all S ∈ {A,A′,B,C[,D]} and τ grid
per-sample oracle
identity components (acc₀, TPR, FPR, r, d)(τ)
implicit operating point (FPR_imp, TPR_imp) and dominance gap
AUROC* δ-floor and P_hat(floor pass)
random-gate matched-rate baselines
```

Identity unit test (regression): `Δ(τ) − (helpful − harmful) < 1e-12` on every
written trajectory file before any hypothesis test is run.

## Lean fallback (budget; declare at Week-4 go/no-go)

Drop bf16 arm; halve signal D; reduce Llama to 2 tasks. Target ≈ 95 h vs full ≈ 153 h.

## Freeze contents

- `calibration_floor_manuscript/draft/main.md` (Stage 1 registered report)
- this `ANALYSIS_PLAN_OPT3.md`
- Appendix B prompt skeletons in `main.md`
- `code/cf_core.py`, `sim_trajectory.py`, `sim_validate.py` (instrument)
- `code/pilot_trajectory.py` (plumbing only; not a hypothesis test)
- `code/run_stage2.py` (batch runner; task subset IDs frozen at W1 gate output)

## Pilot (not a hypothesis test)

`code/pilot_trajectory.py` on Qwen3.5-0.8B-4bit, T=2, 7 GSM toys, signals A/B +
changed flag — harness / schema / offline identity + gating recomputation check.
Results do **not** inform H1–H5.

## Stage 2 success criteria

(i) ≥ 30 cells with full identity + ROC + floor delivery and cluster-bootstrap CIs;
(ii) H1 bidirectional prediction decided under §Primary table;
(iii) H2 pass-cell gain + fail-cell TOST delivered;
(iv) H2m gap distribution + gain correlation delivered;
(v) five-signal ranking + B-last test delivered;
(vi) one-command recomputation from the frozen trajectory library.

## Amendment log (post-freeze; does not modify the frozen hypotheses/thresholds above)

**2026-07-14 — Lean fallback declared + Llama arm dropped.** Per the Week-4
go/no-go this plan itself reserves ("Lean fallback" section above: drop bf16
arm, halve signal D, reduce Llama to 2 tasks; target ≈95h vs ≈153h), this run
adopts the lean fallback. Beyond that: **the Llama-3.2-3B-Instruct family arm
is dropped entirely** (not reduced to 2 tasks) per explicit user instruction,
not a compute/time constraint. Consequence: H1/H2/H5 conclusions from this
Stage 2 run are Qwen3.5-only; no cross-family (H1-generalizes-across-families)
claim is in scope. See `calibration_floor_manuscript/AGENT_HANDOFF.md` and
`draft/main.md` §13 for the corresponding narrative.

**2026-07-14 — Holdout Isolation Protocol implemented.** `code/evaluate_holdout.py`
implements the protocol above (seal / select-tau / decrypt-eval, non-replayable
phases). Applied retrospectively (`--retrospective` flag, explicitly excluded
from H1/H2 primary evidence) to the four pre-existing W1 screen cells; applied
prospectively (primary-eligible) to every cell generated from this date onward
via `code/run_queue_lean.sh`.

**2026-07-14 — H2m instrument bug fixed.** `extract_mcq`'s permissive
any-standalone-letter fallback was removed (see `draft/main.md` §13 for the
mechanism); MCQ token budget raised 256→384. Trajectories generated before
this fix (the four W1 cells) should not be used for H2m conclusions.

**2026-07-16 — Extraction/completion admission gate added; contaminated
cells identified and the worst offenders re-generated.** Auditing the lean
queue's output (all 17 cells from `code/run_queue_lean.sh`, generated
2026-07-14/15) found that `a0_answer`/`yf_answer` were frequently `None`
(generation truncated at `max_tokens` before any answer marker) or a literal
echoed placeholder (the model outputs `<answer>`/`<letter>` verbatim instead
of substituting a value) — both silently counted as "wrong" in every
downstream accuracy/identity computation. Rates ranged from 0% (HumanEval,
MBPP — code-kind extraction is more forgiving) to ~60-90% (MATH, MMLU,
TriviaQA, most 2B-scale cells). This is a new gate, not in the original W1
admission-gate list (floor/rigidity/signal): `cf_core.extraction_gate_passes`
(threshold 0.25 on both `frac_a0_bad` and `frac_yf_bad`; see
`cf_core.extraction_completeness`), checked via `code/check_extraction_gate.py`.
Of 22 generated trajectory files at audit time, only 7 passed: `0.8b_arc`,
`4b_arc`, `4b_gsm8k`, `4b_humaneval`, `4b_mbpp`, `9b_humaneval`, `9b_mbpp`.

Root cause fixed in `run_stage2.py`: (a) task/review prompts reworded to give
a concrete worked example (`#### 42`) instead of a bracketed placeholder
(`#### <answer>`), which the model was echoing literally; (b) the revision
prompt now explicitly asks for a brief check rather than a full re-derivation,
cutting revision-turn length; (c) token budgets raised (open 512→1024, MCQ
384→896). Validated by smoke test (n=15): MATH a0/yf-bad 67%/58% → 7%/0%;
MMLU yf-bad 64% → 0%. Both ran *faster* in wall-clock terms than before, since
most samples now complete well under either budget instead of exhausting the
old, smaller one unproductively.

Per the user's explicit instruction, the recovery plan is "gate first, then
re-run only the most critical failing cells": the 9 failing cells that are
core primary-4B-grid or 9B-scale (MATH, MMLU, TriviaQA, CommonsenseQA,
TruthfulQA-MC1 on 4B; GSM8K, MATH, MMLU, TriviaQA on 9B) were deleted
(trajectory + holdout artifacts) and are being regenerated under the fix via
`code/run_queue_priority_refix.sh`. Floor-scale failing cells (0.8B GSM8K/MMLU,
2B GSM8K/MMLU/ARC) are **not** being regenerated — the plan already tolerates
floor cells being gated out of H1/H2 and used for H5 only, so they're kept
as-is and labeled extraction-gated. The two signal-D subsamples
(`4b_gsm8k_sigD`, `4b_mmlu_sigD`) also fail the gate and are not yet
regenerated (P2 exploratory, not on the H1/H2 critical path); redo if H3
signal-ranking work resumes.

**2026-07-18 — PIVOT amendment (tag `prereg-opt3-v3-pivot`): margin
decomposition becomes the primary analysis; probe/regen/paraphrase/family
arms specified before generation.** Trigger: a zero-cost sensitivity check on
the 16 gate-passing cells (`code/decompose_margins.py`, output
`data/margin_decomposition.json`) found that the ALWAYS-revise effect
decomposes as Delta_total = Delta_content + Delta_format_recover +
Delta_format_loss (exact, additive, over extraction categories), and that the
apparent headline effects live almost entirely in the FORMAT terms: e.g.
9B MMLU +0.145 = +0.007 content + 0.138 recover; 4B MATH +0.085 = +0.005 +
0.080; and the pre-fix 4B GSM8K "ALWAYS harmful" -0.068 = -0.003 content
-0.090 format-loss. Content-margin answer-change rates on 4B/9B non-ARC
cells are 0-3%. Since the Stage 1 preregistration was never publicly posted,
we do NOT relabel the pivoted analyses as preregistered; the paper will
present the 16 existing cells as exploratory evidence and the arms below —
specified here BEFORE their data are generated — as confirmatory.

New primary claims the paper will test:
(C1, format-artifact) The apparent ALWAYS-revise effect is dominated by
answer-extraction/format artifacts, in both directions (pre-fix prompts:
negative via format-loss; post-fix: positive via format-recovery).
(C2, content inertia) On the content margin (both answers parseable),
capable models (4B/9B) show |Delta_content| <= 0.03 and answer-change rates
<= 0.05 on non-ARC tasks; real flip dynamics concentrate in weak-model /
MCQ cells.
(C3, squeeze) Confidence gating has no operating niche at <=9B: where
content flips are real (floor scale), the best signal is below the
delta-floor AUROC*; where signals are usable, content headroom
(oracle - max(NEVER, ALWAYS), both-parseable rows) is <= 0.03.

Confirmatory arms (run via `code/run_queue_pivot.sh`, serialized):
- **P1 extraction probe** (`code/probe_extraction.py`): for every a0-bad row
  in every gate-passing cell with >=10 such rows, force a same-turn greedy
  continuation "Therefore, my final answer is" (32 tokens, no new user turn)
  and parse it. Decision rule: C1 confirmed in a cell if probe accuracy on
  a0-bad rows >= 0.8 x the revision's own recovery accuracy on those rows
  AND probe fidelity on an n=40 a0-OK control (agreement with the already
  extracted a0_answer) >= 0.90. Caveat recorded: prompts are rebuilt with
  current loaders; pre-fix cells' instruction wording differed slightly.
- **P2 harness-consistency regen**: 4B ARC, 4B GSM8K (replacing pre-fix
  files, which move to `data/archive_prefixprompt/` as the C1 before/after
  evidence) + new 9B ARC, n=400, post-fix prompts, full seal/select/decrypt.
- **P3 floor cells**: 0.8B/2B x GSM8K/MMLU/ARC, n=300, post-fix, full
  sealed pipeline. Prediction (C2/C3): content-margin change rate > 0.05 and
  content harm > 0.02 appear at this scale, with best-signal AUROC below
  the delta-floor AUROC* in lambda>1 cells.
- **P4 paraphrase arm**: review-template variants v2 (re-derivation
  inviting) / v3 (terse) on 4B GSM8K + 4B MMLU, n=200, generation only
  (`--review-variant`, `REVIEW_OPEN_VARIANTS` in `run_stage2.py`).
  Prediction (C1): |Delta_format| varies by >= 2x across v1/v2/v3 while
  Delta_content stays within +/-0.02 of v1's.
- **Family arm**: Gemma 4 12B via local ollama (`code/run_gemma_ollama.py`,
  think:false, T=0, logprobs from the native API; signals A/B/A'/C, no D),
  GSM8K/MMLU/MATH n=200, sealed pipeline. Prediction: same C1/C2 signature
  as Qwen3.5. Replaces the dropped Llama arm as the cross-family check;
  12B-on-ollama throughput accepted as the cost of zero new downloads.

Demoted to exploratory/dropped (honestly, since none of this was posted):
H3 signal ranking (needs signal-D regen; not on the new critical path),
H4 quantization arm (dropped), H2t tau transfer (exploratory). The sealed
holdout protocol and extraction gate remain mandatory for every new cell.

**2026-07-26 — Coauthor code-review round: ROC/AUROC implementation bug found
and fixed, all downstream floor/LOO analyses re-run.** A coauthor review of
`code/cf_core.py` found two real implementation bugs, independent of the
review-response round above:

1. `roc_points()` sorted scores ascending but then walked thresholds from
   high to low starting the scan index at the low end, so the curve
   degenerated to (0,0) -> (1,1) with no interior points on realistic data.
   This is very likely why the pre-fix binormal goodness-of-fit check in
   §9.3 reported R^2 = 0.999-1.000 with max deviation <= 0.004 -- a degenerate
   empirical curve happens to coincide with the binormal curve's own (0,0)
   and (1,1) endpoints, producing a spuriously perfect-looking fit rather
   than genuine agreement.
2. `auroc()` built ranks from a stable mergesort with no tie-averaging, so
   tied scores were silently broken by array order instead of receiving the
   standard mid-rank (0.5-credit) treatment, biasing AUROC downward on any
   signal with ties -- confirmed on synthetic data (a pure-tie toy case:
   0.25 vs. the correct 0.5; a verbalized-confidence-shaped tied distribution:
   0.647 vs. the correct 0.719).

Both functions were rewritten (standard descending tie-group ROC staircase;
average-rank Mann-Whitney AUROC) and checked against an independent
brute-force reference (pairwise comparison for AUROC, per-unique-threshold
recomputation for the ROC curve) on continuous, heavily-tied, and fully
degenerate synthetic cases -- added as Check 7 in `code/sim_validate.py`.

Blast radius (confirmed by import graph): `decompose_margins.py` (C1),
`analyze_constrained.py` (71% closure figure), `gee_scale_contrast.py` (C2),
`stats_tests.py`, and the sealed-holdout gain/regret numbers (`best_tau` uses
a direct Delta(tau) sweep, not AUROC) do **not** import `roc_points`/`auroc`
and are unaffected. `floor_redo.py` (§9.3), `loo_analysis.py` (§9.4, the C3
dev table, Figure 5) and the synthetic checks in `sim_validate.py` itself do,
and were fully re-run; `draft/main.md` was updated to the re-derived numbers
wherever they changed. This does not reopen the pivot tag or the review-
response round's own tag boundary -- it is a bug fix to the shared instrument,
not a new hypothesis or threshold change, so it is logged here rather than
under a new prereg tag.
