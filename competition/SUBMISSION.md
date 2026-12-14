# Can Ministral turn an EEG request into a cohort query?

- Team lead: @kazumah1
- Track: ft-mistral
- Model: mistralai/Ministral-3-3B-Instruct-2512-BF16
- Branch of the public fork that holds the final code: ft-mistral-eeg

[Interactive writeup](https://huggingface.co/spaces/kazumah/halo-eeg-ministral) · [Adapter](https://huggingface.co/kazumah/halo-eeg-ministral) · [Data and responses](https://huggingface.co/datasets/kazumah/halo-eeg-ministral) · [Reproduction](../agent-docs/eeg/ministral/README.md)

A researcher can change an electrode, a measurement, a minimum count or the direction of a comparison in a sentence. The corresponding query must change too. We trained a rank-64 language adapter with Halo on 1,024 scripted conversations for one epoch. The model sees the request, schema and available labels. Participant values stay local. SQLite handles the arithmetic.

After a [development run](../agent-docs/eeg/transfer-study/MINISTRAL_RESULTS.md), we kept step 256 and [locked a new test](../agent-docs/eeg/transfer-study/CONFIRM.md). Two AI writers each wrote 16 pairs without seeing prior prompts or scores. Both requests must return every required row correctly on two hidden synthetic databases. At three matched sampling seeds the adapter passed **88/96** paired trials, the base passed **0/96** and the base with an example passed **1/96**. A fixed parser passed **19/32** distinct pairs. The 96 trials reuse 32 pairs.

On the same 32 pairs, [Claude Sonnet 4.6 and GPT-5.4](../agent-docs/eeg/ministral/HOSTED.md) passed 29 and 30 respectively in a later single pass. Ministral passed 29 on its first pass. The models used different decoding settings. We cannot infer equivalence.

The trained queries computed all 192 differences correctly. Fourteen answers used `unchanged` where the contract required `within`. We counted every such response as a miss. The adapter learned one query pattern. A structured form can handle the same calculation. We did not test general SQL or clinical interpretation.

[Instruction following](../agent-docs/eeg/transfer-study/CONFIRM_RESULTS.md) fell from 18/36 to 12/36. On a separate follow-up it changed from 90/144 to 88/144, with losses on filtering and ordering. Use this adapter selectively for the documented task.

## What transferred

Three [same-seed retrains](../agent-docs/eeg/ministral/REPEATS.md) completed 73, 90 and 94 pairs out of 96. We retained the original model. On the first pass it completed 30/32 pairs after field renaming and 0/32 on a grouped report. On a new set of 32 pairs across three seeds, adding preference training cut completion from 93/96 to 66/96. [Regrade all controls](../agent-docs/eeg/ministral/SENSITIVITY.md).

A [separate trial-level adapter](../agent-docs/eeg/ministral/EPOCHS.md) learned to combine artifact exclusion, minimum counts, per-trial changes and aggregation. It solved 12/16 questions about a combination withheld from training and validation, compared with 2/16 for untuned Ministral given three examples and 16/16 for each hosted model. On a follow-up, reversing the order of a reference list flipped correct subtraction to the reverse query on 42/64 requests. We would check contrast direction before using the results.

## Reproduction

From this checkout on one Linux H200 Docker host, run `python -m projects.eeg.lab.ministral_judge` for the paired comparison. Run `python -m projects.eeg.lab.ministral_retrain` to repeat the [recipe](../examples/sft/ministral3/ministral-3b-eeg.yaml) at seed 42. The host wrappers use the public Halo image. We measured inference and offline grading separately and verified the saved-answer replay.

## Platforms used

OpenRouter supplied 256 synthetic-only calls ($1.40) across two hosted comparisons. This submission enters only ft-mistral.

Hugging Face Jobs supplied one prepaid H200 per training or inference job. Training took 229.8 seconds in the trainer. The two confirmation and follow-up jobs together reduced the prepaid balance by about $0.50. The Hub hosts the data and weights. Spaces hosts the interactive replay. We reused the scripted query generator from our Qwen experiments, Mistral weights and tokenizer, Halo SFT, Transformers, PEFT and SQLite.

Nine additional prepaid H200 jobs covered three retrains, preference training, two interface checks, trial training and two label-order controls. The retrain trainers took 240.4, 248.9 and 216.3 seconds. The trial trainer took 207.4 seconds. These times exclude setup and scoring.

## Acknowledgment

- Rules read and accepted by: @kazumah1, 2026-12-02
