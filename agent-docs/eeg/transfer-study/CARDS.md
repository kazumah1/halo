# Transfer study artifact descriptions

## Candidate model

Qwen3-4B-Instruct-2507 with a rank-64 LoRA for recorded alpha-power comparisons. Prepared for the White Circle Halo Competition, ft-hf. This is the second, exploratory adapter. It starts from [the pinned base](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554). Retain the base model's license and attribution. The adapter is at `candidate/serving/adapter`. Use the [receipt](checkpoint.json) to identify the weights.

The model chooses an analysis and initiates calls to a tool environment that implements the signal processing. Given a request, recording metadata and tool replies, it should report the signed dB change or a supported reason to abstain. It does not consume EEG arrays. It is limited to the v4 spectral tool protocol and has no established clinical use. A wrong plan can return a plausible number. Validate the requested direction, channel set, flag policy, minimum and receipts before accepting a result.

One stock Halo SFT run used seed 42 and 64 gradient updates. The dataset and update budget changed together. Results cannot attribute gains to any single change. See [the study](README.md) and [reproduction guide](REPRODUCE.md) for exact settings, failed cases and general checks.

## Training dataset

Prepared for the White Circle Halo Competition, ft-hf. The source file `export/train.jsonl` contains 144 programmatically generated conversations with a tool schema. The file name describes the input to preprocessing. The actual training split consists of 128 rows. A further 16 distinct recording lineages are reserved for validation. The empty raw test file contains no evaluation items. Use `ready/dataset/eeg-preflight.json` to verify the final split contents and assistant labels. All trajectories are scripted using synthetic signals and verified by replay. The generator varies direction, requested channels, amounts and units, supplied flags, artifacts and insufficient evidence. No human recording appears in training. The primary risks are repeated language patterns and dependence on the specific tool API.

## Evaluation dataset

Prepared for the White Circle Halo Competition, ft-hf. Each panel contains a frozen cohort, the public cases, the trusted verifier inputs and a separate pair assignment. Keep trusted and pairing data out of the model context. The 24 synthetic recordings were generated independently. The public EEG panels use 24 people twice and 40 different people once. Report the repeated preprocessing measurements separately. See [the data credit and preprocessing description](REPRODUCE.md#data-credit) for PhysioNet attribution and [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/). Retain those notices with derived data. The full coverage survey includes all 109 participants and contains no model outcomes. All panels are development data.

## Files and attribution

The [model repository](https://huggingface.co/kazumah/halo-eeg-alpha) contains the seed-42 adapter at its root. The [dataset repository](https://huggingface.co/datasets/kazumah/halo-eeg-alpha) contains the primary packet, a separate 24-recording wording challenge and both training replicas. Use [the judge guide](JUDGE.md) for the extracted layout and [the interactive writeup](https://huggingface.co/spaces/kazumah/halo-eeg-alpha) for examples. Project-generated synthetic material and adapters are offered under Apache 2.0. The derived public EEG inputs retain the source attribution and terms above.
