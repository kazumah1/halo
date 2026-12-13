# Halo EEG posterior alpha adapter

Hugging Face front matter for the model repository:

```yaml
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: peft
tags: [halo, lora, eeg, tool-use, white-circle-halo-competition]
```

This adapter was made for the White Circle Halo Competition (track `ft-hf`) and trained with [Halo](https://github.com/whitecircle/halo). **Team lead:** @kazumah1. Writeup: `<writeup Space URL>`

## Model and task

The LoRA adapter starts from Qwen3-4B-Instruct-2507. The model operates as a policy inside Halo's spectral v4 environment. It inspects a synthetic recording, selects the requested regions and conditions, checks data quality, commits the evidence minimum, and reports a signed alpha-band power contrast or an abstention with a reason. The tools return the measurements and bind the submission to its evidence. [Pinned Qwen base](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)

The expected input is a registered synthetic recording at 250 Hz and a request for the specified spectral protocol. Use the adapter with the matched Halo system prompt, schemas, and tool budgets. The release evidence covers this fixed workflow. Clinical interpretation and application to real recordings require separate validation.

## Training

Stock Halo trained three LoRA adapters for the same 24-step recipe on one H200 per run. The 40-row dataset contains 38 unedited teacher episodes and two projections that remove prose from the terminal QC submission. Each row replays and earns a correct grade. Halo used 35 rows from training lineages and five validation rows from distinct training-only lineages. [Dataset card](dataset-card-draft.md)

| Field | Status |
| --- | --- |
| Adapter repository and revision | Step-24 artifacts for seeds 42, 43 and 44. Release locations await participant review. [Checkpoint receipts](evidence/sealed-aggregate.json) |
| Base revision | `cdbee75f17c01a7cc42f958dc650907174af0554`, [Apache-2.0](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/LICENSE) |
| Training and validation dataset revisions | Export manifest SHA-256 `f910f29c4876f644a965788a09681ba923153e733d99620a5656008b1bc405c2` and preflight SHA-256 `628a5ba2ad251a417118636dc0272c487cf308d60ddab88a6483242802fa7aa2` |
| Actual recipe, seeds, steps, and hardware | Stock Halo LoRA, seeds 42, 43 and 44, 24 steps, one H200 per run. [Recipe](../../../examples/sft/qwen3/qwen3-4b-eeg-lora.yaml) |
| Adapter license | Apache-2.0, matching the base model |

## Evidence

On a preregistered holdout of 72 new recording pairs over three runs, the adapter solved both requests of a pair in 169 of 216 trials and the base in 76, a difference of +43.1 points with a 95% recording-clustered interval of +33.8 to +51.9. It solved 375 of 432 episodes, all without the recovery prompt, against 241 for the base, 95 of them without it. Truncations rose from 7 to 24 of 432. [Holdout report](evidence/holdout-report.json)

On 53 sealed cases with three matched repetitions, base and LoRA solved 120 and 128 of 159 episodes. The paired difference was +5.03 percentage points, with a 95% recording-clustered interval of −7.19 to +16.98. Success without the submission recovery prompt increased from 62 to 128 of 159, a difference of +41.51 points with a 95% recording-clustered interval of +25.31 to +57.05. [Sealed aggregate](evidence/sealed-aggregate.json)

Clean-window abstentions fell from 15 to 13 of 18, unresolvable-power abstentions from 6 to 5 of 9, and ROI-channel abstentions rose from 14 to 26 of 27. Answerable success was 85 versus 84 of 105, and truncation rose from 0 to 14 of 159 episodes. These results cover the synthetic spectral workflow. [Abstention breakdown](evidence/sealed-abstention-aggregate.json) · [Scripted fixture](fixture-demo.json)

The fixed MMLU diagnostic was inconclusive. At 64 tokens, 77 of 100 replies in each arm hit the cap. At 512 tokens the native grader recorded 48 correct for the base and 52 for the seed-42 adapter, but it often took an option letter from the reasoning. Where the grader and the final-answer audit both extracted a letter, they disagreed on 18 of 43 base replies and 15 of 54 trained replies. The result cannot establish retention or regression of general capability. [Diagnostic aggregate](evidence/general-diagnostic-aggregate.json)

The one-letter follow-up scored 71/100 for the base and 72/100 for seed 42. After rotating the options both scored 67/100. Both got 59 questions right in both orders. [Forced-choice check](evidence/forced-choice.json)

With the same seed-42 adapter across three sampling seeds on 24 new recordings, 55 of 72 pairs passed against 26 for the base. A checklist prompt solved two pairs through native calls but 60 when a client submitted JSON replies verbatim. Choosing the client can change which approach works best. [Fixed-weight experiment](fixed-adapter.md) · [Study and limitations](writeup-draft.md)

On 24 more synthetic recordings with the same adapter, native pairs solved out of 72 were 44 for the base and 41 for the adapter with the ordinary prompt. With the same checklist, the base solved 4 and the adapter 59 (+76.4 points, 95% interval +61.1 to +90.3). Allowing verbatim JSON before a reminder gave 57 and 59 (+2.8 points, interval -9.7 to +15.3). [Matched prompts and clients](checklist-transfer.md)
