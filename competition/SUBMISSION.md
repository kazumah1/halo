# Can one EEG query model keep the sign when the labels move?

- Team lead: @kazumah1
- Track: ft-mistral
- Model: mistralai/Ministral-3-3B-Instruct-2512-BF16
- Branch of the public fork that holds the final code: ft-mistral-eeg

[Interactive writeup](https://huggingface.co/spaces/kazumah/halo-eeg-unified) · [Adapter](https://huggingface.co/kazumah/halo-eeg-unified) · [Data and answers](https://huggingface.co/datasets/kazumah/halo-eeg-unified) · [Study](../agent-docs/eeg/ministral/UNIFIED.md)

“Subtract A from B” asks for B minus A. A query can run perfectly and still reverse that comparison. We trained one rank-64 Ministral adapter with Halo on 3,072 scripted conversations. We varied label order, phrasing and study context. The model sees a schema and formulas. It writes SQLite to filter EEG trials, check both conditions and compute per-person differences or paired statistics. The measurements stay local.

We fixed seed 42 and step 768 before scoring. An independent AI writer supplied wording for 48 scenarios. Each block requires all 12 variants to work on four synthetic tables. We change subtraction direction, list order or presence, and output type. Decoding seeds 1042, 1043 and 1044 repeat the same scenarios.

| Model | Complete blocks |
|---|---:|
| Untuned Ministral | 0/144 |
| Untuned with five examples | 0/144 |
| Earlier balanced adapter | 80/144 |
| Unified adapter | **111/144** |
| Separate training replication, seed 73 | 105/144 |

The adapter solved the same 37 of 48 scenarios across seeds. Against the planned comparator, balanced, it gained 21.5 percentage points overall but lost on peak power change (27/36 vs 30/36). It had three times as much training data. Removing scenario 39, which shared one parameter combination with training, gave 108/141 versus 77/141 for balanced.

Across 576 list swaps, 540 answers stayed correct and 36 stayed reversed. All 1,580 correct queries matched reference SQL exactly. This supports drafting a familiar analysis for human review. Check the sign and labels. We did not test clinical interpretation. On a small instruction check the unified fit scored 19/36 against 26/36 for the earlier mixed fit.

A second run with both models together reproduced the block scores. We reassigned the same subtraction phrases and replaced the 96 condition names with numbered cues. The unified model passed 108/144 blocks (1,602/1,728 queries) and untuned passed 0/144 (1/1,728). Of 576 list swaps, nine turned correct answers into reversals and three produced other misses. The calculations and table values stayed fixed.

On the first 16 scenarios, repeating the required output columns improved GPT-5.4 from 2 to 10 full scenarios and Claude Sonnet 4.6 from 1 to 5. The unified model stayed at 12. This was a one-pass diagnostic with different sampling settings. We chose the reminder after reading the hosted errors.

## Reproduction

Inside the pinned Linux Halo image, run `python -m projects.eeg.lab.unified_node` from the submitted checkout. On a Linux Docker host, run `python -m projects.eeg.lab.unified_judge --retrain` to repeat training and evaluation. [Replay details](../agent-docs/eeg/ministral/UNIFIED_REPLAY.md) cover the saved responses. The full in-image run reproduced both response files and the offline scoring report on one H200. It took 23 min 53 s including base model download, inference and grading, with a mounted copy of the adapter. The 24-minute estimate excludes provisioning and fetching the adapter.

## Platforms used

Hugging Face Jobs ran 18 jobs on one H200 each. Primary trainer time was 720.0 seconds excluding setup and separate evaluation. The Hub holds weights and data. Spaces presents saved answers. OpenRouter provided 576 synthetic calls ($3.63 in credits) for Claude and GPT comparisons, including the output reminder. Two earlier comparisons used another 256 calls ($1.40). We reused the Ministral base and tokenizer, Halo SFT, Transformers, PEFT, SQLite and our earlier trial generator.

[Public post](https://x.com/kazumahakushi/status/2132382503583588370)

## Acknowledgment

- Rules read and accepted by: @kazumah1, 2026-12-02
