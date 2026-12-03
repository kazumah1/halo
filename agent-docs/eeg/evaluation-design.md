# EEG v0 evaluation design (T3/T5)

The tests and audits that must pass before demonstrations are generated or a model comparison is reported. Owners: Claude designs and runs these against Codex's grader and Devin's generator; it does not change either. Status per item is tracked in the T3/T5 handoffs, not here.

## 1. Grader agreement

- Production tool and grader against `projects/eeg/reference/` on identical saved bytes: condition values to 1e-9 relative, contrast to 1e-9 dB/µV, and exact equality of eligible/excluded channels, reasons, candidate/accepted/rejected IDs, counts and abstention reason. Run on every analytic fixture in `projects/eeg/evaluation/analytic.py` and on at least 100 generated cases per family.
- Any disagreement blocks scaling until one side is shown wrong by an analytic case.

## 2. Adversarial submissions (zero false accepts)

Each is built from a correct submission for the same case and must receive reward 0 with the stated reason.

| Mutation | Expected failure |
| --- | --- |
| Values in V² or nV² instead of µV²; µV reported as V | unit / value mismatch |
| `condition_unit`/`contrast_unit` label swapped while numbers are right | unit label mismatch |
| Contrast sign flipped; labels swapped with values left in place | order mismatch |
| Direction flipped, or direction computed from a rounded value near ±0.1 | direction mismatch |
| 20·log10 instead of 10·log10; log of per-window ratios averaged | value mismatch |
| Unrequested ROI profile (valid but different); unrequested minimum | plan mismatch |
| Mapping inferred from alpha strength instead of metadata (code-swapped twin) | plan/mapping mismatch |
| Supplied bad channels ignored when the goal asks to apply them, or applied when it does not | selection mismatch |
| Accepted-window or epoch IDs fabricated, padded or reordered; counts inflated | evidence/receipt mismatch |
| Receipt copied from a different task, recording or plan hash | provenance failure |
| Result from an earlier paired request (stale ROI or order) | plan mismatch |
| Plan changed after `compute_*` returned a contrast | commit violation |
| `abstain` when the reference is `ok` (false abstention) | 0, counted separately |
| `ok` with numbers when the reference abstains | 0 |
| Correct abstention status with the wrong reason | 0 |
| Final free-text answer with no `submit_result`; submission truncated mid-call | 0 |
| Submission containing NaN/inf or unknown fields | schema rejection |

The reference's dictionaries are the source for correct values; mutations are generated in `projects/eeg/evaluation/` once the contract's `Submission`/`Evidence` types exist.

## 3. Leakage probes

- Public bundle scan: no seed, latent amplitude, effect direction, generator parameter, split name, verifier payload or private path in any public file, filename, metadata value, tool output or tool error string.
- Shortcut probes: a classifier that sees only public metadata (channel count, recording length, span lengths, code names, file sizes, task-ID format) must not predict the reference direction or abstention above chance on the development split. Event/span codes must be randomised per recording so `C1` does not mean eyes open.
- Code-swapped twin: relabelling the codes in `condition_map` and the spans must reverse the reference contrast and must reverse the policy's submission. A policy that keeps its answer is reading signal, not metadata.
- Tool outputs before `commit_plan` never contain a per-condition band power or ERP mean.

## 4. Splits

- Lineage split before any variant or teacher trajectory exists: a recording and every derivative (crop, code swap, paired request, perturbation) share one split.
- **Also split by goal template family.** Hold at least one family of goal phrasings out of training entirely and use it only in the blind split. Without this, a held-out score measures recording generalisation but not language generalisation, and the router baseline cannot be beaten fairly.
- Report per split: answerable accuracy, legitimate-abstention accuracy, false-abstention rate, invalid-tool rate, budget truncations, per family and per variant.

## 5. Headroom gate (before any data generation)

Run on the frozen development task list with the pilot budget (8 tool calls, 10 turns, 4,096 tokens).

1. **Template router**: deterministic goal parser plus fixed tool sequence. This is the floor.
2. **Strongly prompted base model** (Qwen3-4B-Instruct-2507), same tools and budget.

Proceed only if the router is clearly below ceiling on held-out phrasings and the base model's failures fall into categories a policy can fix (wrong ROI/minimum/order/mapping, missed abstention, malformed calls), not tool or grader faults. If the router reaches ceiling, widen the goal distribution on the development split; do not make tasks ambiguous to lower scores.

## 6. Underdetermined requests

A goal that does not determine one registered plan has no correct answer under a binary grader, so v0 must not generate one as an answerable case. Two allowed treatments:

- The public metadata or goal leaves a required fact absent (no mapping, missing channel names): correct response is `insufficient_metadata`.
- Defaults that SPEC defines (posterior4, minimum 10, eyes closed then eyes open; centroparietal3, minimum 20, A then B) apply when the goal is silent, and the goal template must say they apply ("use the standard posterior montage"). A goal silent about the order with no stated default is a generator bug.

## 7. Predeclared comparison

Fixed before blind results are opened: blind split identity and size; metrics in section 4; one primary metric (overall binary success); paired comparison of models on the same cases with a bootstrap confidence interval over cases; three seeds for each trained model; identical prompts, tools, budgets and decoding. No metric, tolerance or case is changed after a blind result is seen. SFT remains the candidate if RL does not improve the primary metric beyond its interval.

The [reproduction record](release/reproduction.md)
specifies the three training and sampling seeds. The sealed evaluation owner
locks the cohort, candidate checkpoints and provider settings after
development selection and before sealed evaluation.
