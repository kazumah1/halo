# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: None
- Team lead: @kazumah1
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Halo runs a tool-based EEG environment for posterior alpha contrasts on synthetic recordings. Stock Halo LoRA teaches the policy to submit a measured contrast or an evidence-backed abstention. The dataset uses 38 unedited teacher episodes and two exact-replay QC episodes with prose removed from the final submission turn.

## Result

On one H200, over three matched repetitions on 53 sealed cases, the base solved 120 of 159 episodes and LoRA solved 128. The 95% recording-clustered interval for the paired difference was −7.19 to +16.98 percentage points. Success without the recovery prompt rose from 62 to 128 of 159 episodes, with an interval of +25.31 to +57.05 points.

## How to reproduce

The checkpoint receipts and result digests are recorded. The token-free one-node command passed offline verification and awaits a timed NVIDIA replay. [Reproduction instructions](../agent-docs/eeg/release/reproduction.md) · [Sealed aggregates](../agent-docs/eeg/release/evidence/sealed-aggregate.json)

## What it builds on

The environment builds on Halo. Qwen3-4B-Instruct-2507 supplied the base policy, Qwen3-30B-A3B-Instruct-2507 supplied teacher demonstrations, and 100 MMLU test questions supplied the general-capability diagnostic. The manifest identifies the exact source revisions.

## Limits

Synthetic EEG under a fixed posterior alpha protocol. ROI-channel QC abstentions improved from 14 to 26 of 27. Clean-window abstentions declined from 15 to 13 of 18, unresolvable-power abstentions from 6 to 5 of 9, and answerable accuracy from 85 to 84 of 105. The trained arms truncated 14 of 159 episodes. The general-capability diagnostic was inconclusive because of answer-extraction errors and truncation. Clinical use, real-recording generalization, and improvement on ERP tasks are outside the evaluated scope.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @kazumah1, 2026-12-02
