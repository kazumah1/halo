# A prospective wording challenge

Frozen on 13 December 2026 before scoring. We know which kinds of mistakes motivated this test, including errors with references and minimum units. A separate coding agent wrote the wording after model selection, with access to this context and the generation code. It did not inspect training rows or model transcripts. The language comes from sixteen authored patterns. This is a **model-blind development challenge**, distinct from the original sealed evaluation and from independent human validation.

## Comparison

The primary outcome is native pair completion with the same checklist on the base and fixed new adapter. Both requests must pass on the same recording and sampling seed. Keep every seed (1042, 1043, 1044) and every pair, including reversals that fail. Report first-response verbatim JSON acceptance for the base as a stronger software control. Compare the previous adapter if run. Pair completeness, correct plan commitment and supported decisions are separate outcomes. Treat the 24 recordings as the sampling units, with three samples each. Resample recordings within pair type. These comparisons do not estimate uncertainty from training or from the full population of possible prompts.

## Design

Generate synthetic development recordings with the existing paired generator and a separate seed namespace. Keep the signals, acquisition metadata, verifier plans and tool contract unchanged. Give the generated lineages challenge-specific IDs. Preserve each original generation spec and record the replacement wording alongside it. All 48 requests specify electrodes and the flag policy.

- Eight pairs express the same contrast and eligibility rule in different words, switching units between seconds and windows.
- Eight pairs exchange the two condition names. Both measurements must exist and the signs must reverse.
- Eight pairs change only the minimum clean data requirement. Four keep the number 20 constant while changing the unit. Every pair switches from a numerical answer to an abstention.

The generator checks each relation against the signal-derived reference. An initial dry run revealed a repeated prompt across recordings. We changed the eligibility sentence for the equivalent requests and required 48 distinct prompts before freezing. We did not select recordings by model performance. These requests are unambiguous by design. Clarifying genuinely ambiguous requests is outside this protocol.

## Input lock

Run from the repository root in the study environment, using a new output directory.

```bash
python -m projects.eeg.transfer_study.blind /tmp/wording-study
```

The run writes `wording.json`. Compare the dataset and pairs below when rebuilding elsewhere. Freeze metadata also binds the local source revision and path. Use a new integer with `--seed` to generate fresh recordings using the same language patterns.

| Item | Value |
|---|---|
| Seed | 18351973 |
| Dataset SHA-256 | `21883d7973dfd4a91f11fbb0f8df9f1d366529ede743ad6cd3531caf98d844c0` |
| Pairs SHA-256 | `a8d72aeff1e2c06e6d2d94254b88de44907e2cc8886764092cf872d8bf640ac4` |
| Archived freeze SHA-256 | `2e18a8bccd85cc833962aa209ba8808a7e3a91989654bbf2580e2d49bc889287` |
| Generator SHA-256 | `f84673384b9ec5f9445a9ed9849c1326db9e8a69ae4bd8d15871778946f61cad` |

## Planning control and audit

A small deterministic parser built for this explicit grammar matches **48/48 plans** (both requests on 24/24 recordings). It takes the public request and the inspected code map. The scorer compares the entire result with the required plan and counts unsupported requests as failures. Recompute with

```bash
python -m projects.eeg.transfer_study.blind_parser /tmp/wording-study
```

The same author wrote the patterns and parser. The rules were written after the input lock, without inspecting model transcripts. They show how far simple software can go in a tightly specified language. This is an in-grammar planning control. It does not execute the analysis, submit receipts or measure general language understanding. Compare it with plan correctness only. For fixed lab forms, explicit fields and deterministic validation may be preferable.

After freezing requests we extended the offline trajectory audit to recognize the wording “10 two-second windows of clean EEG” and its variants with 20 or “data”. The expression only affects reporting. We checked that every request resolves to the minimum in its verifier and left prompts, model settings, tools and grading unchanged. The [overlap report](blind-isolation.json) checks both training exports. The largest word-set Jaccard similarity with candidate training wording was one third.
