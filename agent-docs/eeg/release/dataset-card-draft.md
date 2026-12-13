# Dataset card draft for the synthetic EEG alpha-contrast demonstrations

Hugging Face front matter for the dataset repository:

```yaml
license: apache-2.0
task_categories: [text-generation]
tags: [halo, eeg, tool-use, synthetic, white-circle-halo-competition]
size_categories: [n<1K]
```

This dataset was made for the White Circle Halo Competition (track `ft-hf`), and the adapters trained on it were trained with [Halo](https://github.com/whitecircle/halo). **Team lead:** @kazumah1. Writeup: `<writeup Space URL>`

## Summary

Tool-use conversations in which a policy answers a natural-language EEG analysis request through five typed tools (`inspect_recording`, `summarize_qc`, `commit_plan`, `compute_spectrum`, `submit_result`) under the spectral contract v4. Release eligibility requires a complete episode that replays call for call on a fresh environment and earns credit from the production grader. The synthetic recordings support evaluation of the analysis workflow. Human physiology, clinical interpretation, and ERP tasks are outside this dataset's scope.

## Source tasks

| Item | Value |
| --- | --- |
| Generator | `spectral_gen_v3`, generated at commit `f06fb6c1` |
| Collection config | `projects/eeg/data/configs/spectral_train_count_boundary_v1.json` |
| Lineages | 232 source lineages (220 standard and 12 count-boundary); 204 emitted a non-blind task |
| Collection manifest | Codex's corrected rebuild, sha256 `241fd56577637cf7d138169a73818934887c4fb33d59efdc14a6ad2387e57625`, which records `source_commit` `f06fb6c1` |
| Task-ID assignments SHA-256 | `3de3681ec7ce6c183894663a7aa7bebe1c828c1d3cdf10cf6f7b5fe7d15bdf0c` |
| Protocol | `alpha_welch_v0` (section 3 of `agent-docs/eeg/science.md`), 250 Hz float64 volts |
| Contract | spectral v4, contract sha256 `94141fdcfbd6649e4e8ac6f6203c5592614d65a343c063a131428521bb12b077` |

Each recording is seeded 1/f background with spatially weighted alpha, line noise, drift, non-ROI blinks and muscle bursts, and one of ten variants. The variants are: clean, artifact windows, flat channel, dead channel, supplied flags, missing ROI channel, insufficient windows, insufficient metadata, matched power and unresolvable power. Condition codes, channel order, montage subset, reference label, block layout and goal wording vary by seed.

## Eligible pool and pilot selection

The training split holds 323 tasks. Sixteen of them share a whitespace- and case-normalized goal with a frozen development case (Codex's `spectral-cb1-goal-exclusions.json`; `training_mix.py` finds the identical set). Those are excluded, which leaves 307 eligible tasks with 9 complete count-boundary pairs.

The revised teacher selection holds 60 tasks on 54 lineages. It replaced four tasks, including both members of one count-boundary pair, to remove three exact normalized goal matches while preserving the fixed sealed cohort and the planned coverage.

| Expected outcome | Tasks |
| --- | --- |
| Answerable (complete result) | 48 |
| QC abstention (metadata 2, ROI channels 2) | 4 |
| Measured abstention (clean windows 7, band power 1) | 8 |

- **Count boundary:** 6 complete pairs (12 tasks), each a 20-second and a 40-second request on one recording where only the minimum changes the outcome.
- **Answerable directions:** 22 first higher, 20 second higher, 6 within resolution.
- **Goal wording families:** `direct` (30) and `lab_request` (30) only.
- **Abstentions:** 12 of 60 (20%), the launch kit's initial target.

## Isolation

The pool and the selection were checked against the frozen original 48-case cohort, the frozen 40-case minimum pairs, the v0 collection and the supplemental minimum-pair build. The checks are:

- no development or blind task;
- no shared normalized goal;
- no shared task ID, signal digest, seed or scale/sign-invariant signal fingerprint;
- no lineage that is a non-train lineage elsewhere;
- no held-out wording family, held-out phrasing marker or window wording.

The independent audit found zero overlaps between the final 40-row export and the two frozen development cohorts. The separate custodian audit found zero overlaps with the 53 sealed cases. The generator produced those sealed cases in a separate workspace. [Sealed result and isolation receipt digest](evidence/sealed-aggregate.json)

## Demonstrations

| Item | Value |
| --- | --- |
| Teacher | `Qwen/Qwen3-30B-A3B-Instruct-2507` at `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe` (Apache-2.0) |
| Revised raw run | 84 attempts on 59 tasks through 411 requests. Production replay accepted at least one attempt for 47 tasks. Eligibility rejected 13 attempts for the wrong literal minimum and 5 for assistant prose. |
| Raw export | 38 rows, including 5 complete count-boundary pairs and 5 measured abstentions. The batch fell short of the required 3 QC abstentions with 2. |
| Training source | 38 unchanged rows plus 2 independently validated terminal QC projections. In all, 31 answerable rows, 5 measured abstentions and 4 QC abstentions. |
| Halo data split | 35 training rows and 5 validation rows. The validation rows come from five whole training-only lineages. All five boundary pairs and all nine abstentions are in training. |
| Cost | The revised teacher run used $0.7515 in prepaid credits by observed account balance change. |

Both projected rows already passed exact replay. The projection removes prose attached to each final successful QC submission. Every tool call and response is identical to its source. The manifest labels the two projections and records their parent and updated digests.

Acceptance requires:

- identity and structure checks;
- the episode budgets: 8 tool calls, 10 assistant turns and 4,096 completion tokens;
- no tool errors, including errors the episode later recovered from;
- a recorded submission;
- a same-runtime replay that exactly reproduces the tool results after receipt IDs are aligned;
- a production grade of 1.

Trajectories rescued by the submission nudge are excluded. The SFT validation split takes whole training lineages; the frozen development cohorts are used for neither training nor validation.

The reviewed pilot uses the exact verifier. The optional native archive importer and cross-platform numeric tolerance are separate development work.

## Limitations

- Synthetic signals with a fixed protocol. Results show workflow execution on these recordings only.
- Training wording covers seconds and the default clause only. Window wording is reserved for development and blind evaluation, so the residual ten-window error measured under v4 is not directly trained.
- Under v4 the tool converts seconds to windows. A trained solve shows that the model copies the requested amount and unit, and the tool does the conversion.

## License and reuse

The recording generator uses synthetic inputs. The source code is distributed under the [Halo License](../../../LICENSE), including supplemental terms. The separate dataset is designated Apache-2.0. Its release location is pending. The adapters were trained with Halo for the White Circle Halo Competition. [Study and limitations](writeup-draft.md)

The original 53 evaluation requests shared no normalized goal or recording fingerprint with the 40 exported examples. Eight goals met a character similarity threshold of 0.90. [Isolation receipt](evidence/isolation.json) · [Post hoc sensitivity analysis](evidence/wording-overlap.json)
