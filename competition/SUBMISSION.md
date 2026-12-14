# Can one EEG query model keep the sign when the labels move?

- Team lead: @kazumah1
- Track: ft-mistral
- Model: mistralai/Ministral-3-3B-Instruct-2512-BF16
- Branch of the public fork that holds the final code: ft-mistral-eeg

[Interactive writeup](https://huggingface.co/spaces/kazumah/halo-eeg-unified) · [Adapter](https://huggingface.co/kazumah/halo-eeg-unified) · [Data and answers](https://huggingface.co/datasets/kazumah/halo-eeg-unified) · [Study](../agent-docs/eeg/ministral/UNIFIED.md)

“A positive difference should mean that Soleni falls below Vantora.” Our model wrote SQL for Soleni minus Vantora. We swapped the names in the list of conditions. It made exactly the same mistake.

An earlier adapter often changed its answer when we reordered that list. For this run we varied the wording, study context and list order, sometimes leaving out the list. We trained a rank-64 LoRA with Halo on 3,072 scripted conversations. The model sees the formulas and table schema. We run its SQL locally.

## What counted as a pass

For each of 48 scenarios, we varied the direction of subtraction, the list of names and whether the researcher wanted individual or group results. All 12 queries had to work on all four synthetic tables. We repeated each scenario with sampling seeds 1042, 1043 and 1044.

| Model | Complete scenarios across three runs |
|---|---:|
| Untuned Ministral, with or without five examples | 0/144 |
| Earlier adapter trained with balanced list order | 80/144 |
| Submitted adapter, seed 42, step 768 | **111/144** |
| Independent training run, seed 73 | 105/144 |

The submitted adapter passed the same 37 scenarios each time. On this test, swapping the list never changed a grade. The opening example shows why agreement alone can hide a sign error. [Inspect the saved SQL](https://huggingface.co/spaces/kazumah/halo-eeg-unified).

The earlier adapter still did better on peak power change, 30/36 to 27/36. We tripled the training data, so we cannot attribute the gain to wording alone. One scenario shared a parameter combination with training. Removing it left 108/141 versus 77/141. We supplied the statistical method throughout.

## Reproduction

Run `python -m projects.eeg.lab.unified_node` from this checkout inside the pinned Halo image on one H200. Allow 24 minutes with the adapter mounted. [Replay and retraining instructions](../agent-docs/eeg/ministral/UNIFIED_REPLAY.md).

Built on [Halo](https://github.com/whitecircle/halo/tree/3a2f14edf675a35eb8330a781918df6909521524) · [PhysioNet](https://physionet.org/content/eegmmidb/1.0.0/) · [MNE](https://mne.tools/) · [NumPy](https://numpy.org/) · [SciPy](https://scipy.org/) · [OpenNeuro](https://doi.org/10.18112/openneuro.ds006018.v1.2.2) · [Ministral](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16/tree/ef287ce8b4b5f858eaf679e9d6402265beb8624f) · [Transformers](https://github.com/huggingface/transformers) · [PEFT](https://github.com/huggingface/peft) · [SQLite](https://www.sqlite.org/).

[Public post](https://x.com/kazumahakushi/status/2132382503583588370)

## Acknowledgment

- Rules read and accepted by: @kazumah1, 2026-12-02
