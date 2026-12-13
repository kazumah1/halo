# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: Modal
- Team lead: @kazumah1
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

A Halo environment asks a model to run a posterior alpha contrast on a synthetic EEG recording through five tools and submit a measured contrast or an evidence-backed abstention tied to the tool's receipt. The untrained model often reaches the right value and stops without submitting it. We used stock Halo LoRA to train Qwen3-4B on 35 verified demonstrations and held out five for validation. The dataset uses 38 unedited teacher episodes and two exact-replay QC episodes with prose removed from the final submission turn.

## Result

On a preregistered holdout of 72 new recording pairs over three runs, the adapter solved both requests of a pair in 169 of 216 trials against 76 for the base, a difference of +43.1 points with a 95% recording-clustered interval of +33.8 to +51.9.

In a post hoc replay of those 216 holdout trials, the checklist solved 28 pairs through native calls and 200 when a client submitted its JSON verbatim before any reminder. The adapter stayed at 169, trailing the checklist with that client by 14.4 points (95% interval 7.4 to 21.3). [Client replay](../agent-docs/eeg/release/evidence/holdout-clients.json)

On one H200, over three matched repetitions on 53 sealed cases, the base solved 120 of 159 episodes and LoRA solved 128. The 95% recording-clustered interval for the paired difference was −7.19 to +16.98 percentage points. Success without the recovery prompt rose from 62 to 128 of 159 episodes, with an interval of +25.31 to +57.05 points. An independent replay on a Modal H200 gave 119 against 135 of 159, with an interval of −2.0 to +22.0 points.

In a supplemental test with one fixed adapter (training seed 42) on 24 fresh synthetic recordings across three sampling seeds, both requests passed in 26 of 72 trials for the base and 55 for the adapter (+40.3 points, 95% interval +26.4 to +54.2). A checklist alone solved 2 pairs. An offline client submitting the checklist model's JSON verbatim recovered a total of 60. The adapter's advantage is specific to requiring model-initiated tool calls. [Paired results](../agent-docs/eeg/release/fixed-adapter.md)

On 24 more synthetic recordings with the same adapter, native pairs solved out of 72 were 44 for the base and 41 for the adapter with the ordinary prompt. With the same checklist, the base solved 4 and the adapter 59 (+76.4 points, 95% interval +61.1 to +90.3). Allowing verbatim JSON before a reminder gave 57 and 59 (+2.8 points, interval -9.7 to +15.3). [Four-arm comparison](../agent-docs/eeg/release/checklist-transfer.md)

## How to reproduce

Run `sh projects/eeg/halo/retrain.sh` for all three seeds. Adding `--check-only` reproduced the saved training inputs and configurations byte for byte. The token-free one-node command passed offline verification and awaits its own live run. [Reproduction instructions](../agent-docs/eeg/release/reproduction.md) · [Sealed aggregates](../agent-docs/eeg/release/evidence/sealed-aggregate.json)

## Agents and trajectories

Codex, Claude Code and Devin wrote most of the code and the audits. Agent trajectories are not attached because the coding sessions contain private task data, including the locked holdout.

## What it builds on

The environment builds on Halo. Qwen3-4B-Instruct-2507 supplied the base policy, Qwen3-30B-A3B-Instruct-2507 supplied teacher demonstrations, and 100 MMLU test questions supplied the general-capability diagnostic. The manifest identifies the exact source revisions.

## Limits

Synthetic EEG under a fixed posterior alpha protocol. ROI-channel QC abstentions improved from 14 to 26 of 27. Clean-window abstentions declined from 15 to 13 of 18, unresolvable-power abstentions from 6 to 5 of 9, and answerable accuracy from 85 to 84 of 105. The trained arms truncated 14 of 159 sealed episodes and 24 of 432 holdout episodes, against 0 and 7 for the base. The free-response general check was inconclusive. Base and adapter each answered 59 of 100 forced-choice questions correctly in both option orders. Clinical use, real-recording generalization, and improvement on ERP tasks are outside the evaluated scope.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @kazumah1, 2026-12-02
