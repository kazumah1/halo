# Synthetic EEG evaluation for posterior alpha contrasts

Hugging Face front matter for the evaluation repository

```yaml
license: apache-2.0
task_categories: [text-generation]
tags: [halo, eeg, tool-use, synthetic, white-circle-halo-competition]
size_categories: [n<1K]
```

We made this evaluation for the White Circle Halo Competition, track `ft-hf`. The evaluated Qwen3-4B adapters were trained with [Halo](https://github.com/whitecircle/halo). **Team lead:** @kazumah1. [Study and results](writeup-draft.md)

## What counts as success

The 53 requests ask a model to measure posterior alpha power in synthetic EEG or explain why the data cannot support the requested contrast. Thirty-five requests have a measurable result. Eighteen require abstention, including nine for inadequate ROI channels, six for insufficient clean windows and three for unresolvable band power. A correct answer must be recorded with the required plan and tool evidence. Chat text alone receives no credit. The native evaluator can remind the model once.

This is the original evaluation that was sealed during training. It is separate from the 72-recording paired holdout and the smaller development studies. Use these 53 requests to reproduce a result. Once released they cannot serve as an unseen test for new models. Generate fresh requests for that purpose.

## Files and use

- `cohort/public/<task_id>/case.json` and `signal.npy` contain synthetic metadata and voltage samples read by the tools. No human recordings were collected.
- `cohort/trusted/blind_test.jsonl` contains the requests and verifier specifications. The harness passes only the request to the model. Keep the specifications out of model inputs.
- `cohort/trusted/evaluation.yaml` and `freeze.json` bind the evaluation settings, task order and input hashes.
- `isolation.json` binds the evaluation to the 40-row demonstration export and records the pre-training overlap checks. It belongs next to `cohort/`.

Follow the [paired evaluation and fresh generation instructions](reproduction.md) with this snapshot and the [three adapters](model-card-draft.md). The original design pairs training seeds 42, 43 and 44 with sampling seeds 1042, 1043 and 1044. Count all requests for each seed. Repeated runs of a recording are correlated.

## Limits

There were no exact matches on the recorded isolation checks. A later text audit found eight requests with at least 0.90 character similarity to a demonstration goal. The shared generator and repeated task structure limit generalization. [Wording audit](evidence/wording-overlap.json) · [Isolation receipt](evidence/isolation.json)

The test measures a model's ability to use a fixed set of tools. It provides no evidence for physiological conclusions, patient care, or performance on real recordings.
