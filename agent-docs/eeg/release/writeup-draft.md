# Qwen3-4B learns to finish a tool-based EEG analysis

**Team lead:** @kazumah1

Draft for the White Circle Halo Competition, track `ft-hf`. Base model Qwen3-4B-Instruct-2507, trained with Halo's stock LoRA SFT.

We built a Halo environment in which a model runs a standard EEG analysis through tools and submits a result tied to the evidence it measured. The untrained 4B model often reaches the right number and then stops, writing the answer as text instead of submitting it. Forty verified demonstrations fixed most of that. On 72 new recording pairs that nobody had seen, run under a protocol locked before any model output, the adapter solved both requests of a pair in 169 of 216 pair trials, against 76 for the base model. On the earlier 53-case sealed test, overall success with the harness's reminder rose from 120 to 128 of 159, and that gain is within noise.

## Results

| Test | Base | Adapter | Difference, 95% interval |
| --- | --- | --- | --- |
| Holdout, both requests of a pair solved (72 pairs × 3 runs) | 76 / 216 | 169 / 216 | +43.1 points, +33.8 to +51.9 |
| Holdout, episodes solved | 241 / 432 | 375 / 432 | |
| Holdout, episodes solved without the reminder | 95 / 432 | 375 / 432 | |
| Sealed, solved without the reminder (53 cases × 3 runs) | 62 / 159 | 128 / 159 | +41.5 points, +25.3 to +57.1 |
| Sealed, solved with the reminder | 120 / 159 | 128 / 159 | +5.0 points, −7.2 to +17.0 |
| Sealed, replayed on Modal, solved with the reminder | 119 / 159 | 135 / 159 | +10.1 points, −2.0 to +22.0 |

All intervals are bootstrapped over recordings, so repeated runs of one recording count once. [Holdout report](evidence/holdout-report.json) · [Sealed aggregate](evidence/sealed-aggregate.json) · [Modal replay](evidence/modal-replay/report.json)

## The task

The request asks the model to compare posterior alpha power between two conditions in a recording. It fixes the condition order, the region of interest, the minimum amount of clean data and how to treat channels flagged as bad. The model has five tools: inspect the recording, summarize data quality, commit an analysis plan, compute the spectrum and submit the result. The tools do the signal processing. The model's job is to read the request, choose the right arguments, notice when the evidence is too thin, and submit either a signed contrast or an abstention with its reason. The submission must cite the plan and the receipt the tool issued, so every reported number traces back to a computation.

This is the kind of small, checkable analysis a researcher might hand to a local assistant. A model that describes a result in prose leaves nothing recorded and nothing to audit. A model that submits through the tool leaves a plan, a receipt and a value that a deterministic grader can check.

## Why we built our own benchmark

No public benchmark tests whether a model completes an EEG analysis through tools and binds its answer to evidence, so we wrote one.

- **Exact answers.** The recordings are synthetic, so every case has a known correct outcome, including cases where the right answer is to abstain: too few clean windows, a missing channel in the region, missing metadata, or power too close to call.
- **Independent grading.** A deterministic grader checks the committed plan, the value, the units, the abstention reason and the receipt. Separate code recomputes the expected outcome from the saved recording.
- **Paired requests.** The holdout pairs two requests on one recording. Reversing the condition order must flip the sign. Changing only the minimum must switch between reporting and abstaining. Rewording the request or relabeling the condition codes must not change the answer. A model that has memorized outcomes fails these pairs.
- **One reminder.** If the model stops without submitting, the harness sends one reminder. We count success both ways, because a model that needs the reminder would fail in a plain chat client.
- **Fresh items.** The generator in `projects/eeg/generation/` makes new recordings and requests from a seed. `<command for generating fresh cases, added with the eval command>`

## Data

The training set has 40 rows. Qwen3-30B-A3B-Instruct-2507 wrote candidate episodes as a teacher. A row was kept only if it replayed call for call in a fresh environment and earned a full grade from the production grader, with no tool errors and no reminder. That gave 38 rows. Two more came from correct teacher episodes with the prose after the final quality-control submission removed, tool calls unchanged, and both are labeled as edited. Halo trained on 35 rows and validated on 5 from separate training lineages. [Dataset card](dataset-card-draft.md)

Forty rows were enough because the main gap was finishing, not measuring. In the holdout, the base model reached the correct decision in 246 of 432 episodes but submitted correctly without the reminder in only 95. The adapter reached it in 398 and submitted every success without the reminder.

The evaluation cases were kept apart from the training rows. Every training task was checked against the evaluation cohorts for shared task IDs, signal bytes, seeds, scale- and sign-invariant signal fingerprints, normalized request text and recordings, and for wording reserved for evaluation. Sixteen training tasks whose normalized request matched a development case were dropped. A separate custodian found no overlap between the 40 rows and the 53 sealed cases, which the generator made in a separate workspace. The 72 holdout recordings were generated after training, and the holdout lock includes an isolation receipt against the training export.

## Training

Stock Halo LoRA SFT, 24 steps, one H200 per run, three adapters with seeds 42, 43 and 44. We changed no Halo training code. Our code adds the environment, tools, grader, data pipeline and evaluation harness under `projects/eeg/`. [Recipe](../../../examples/sft/qwen3/qwen3-4b-eeg-lora.yaml)

Before training we compared two tool interfaces on the untrained base. We kept the version in which the model copies the requested amount and unit and the tool converts it, because it solved more cases in both development cohorts (34 to 39 of 48 and 27 to 33 of 40, counting the reminder). Neither difference was conclusive.

## Holdout

We locked the protocol before serving any model: the 72 recording pairs, 24 of each relation, the three adapters, the prompts, a 10-point minimum meaningful effect and the analysis plan. The primary endpoint was the share of pairs where both requests were solved.

| Relation | Base, episodes of 144 | Adapter, episodes of 144 |
| --- | --- | --- |
| Reversed condition order | 81 | 127 |
| Changed minimum | 77 | 107 |
| Reworded or relabeled | 83 | 141 |

Averaged over the three runs, the adapter did better on 49 of the 72 pairs and worse on 5. The gain held in each run, though its size varied: 48, 53 and 68 of 72 pairs solved, against 27, 25 and 24 for the base.

We also ran a prompt-only control: the base model with a written checklist of the steps. It reached the correct decision on both requests of a pair about as often as the adapter (200 against 191 of 216), yet solved both in only 28 pairs, because in 296 episodes it wrote its submission as text and never called the tool, even after the reminder. Instructions alone did not teach the model to submit; training did. Claude Code, one of the agents we used, wrote that checklist.

## Sealed test

We froze 53 held-out cases, the three adapters and the paired sampling seeds before scoring, then ran base and adapter with the same serving configuration three times on an H200. The adapter's large gain is in finishing: success without the reminder rose from 62 to 128 of 159. With the reminder, the base also finishes most episodes, so the overall gain is +5.0 points and the interval includes zero. An independent replay on Modal gave 119 against 135, also with an interval that includes zero. [Abstention breakdown](evidence/sealed-abstention-aggregate.json)

## What got worse

- **Truncations.** They rose from 0 to 14 of 159 sealed episodes, and 7 to 24 of 432 in the holdout.
- **Abstentions.** On the sealed test, correct clean-window abstentions fell from 15 to 13 of 18 and answerable successes from 85 to 84 of 105. Missing-channel abstentions rose from 14 to 26 of 27. In the holdout, abstentions the evidence did not support rose from 7 to 16.
- **A wording error the base shares.** In a separate development test on ERP recordings, with an earlier adapter, requests phrased "A relative to B" were answered as target minus standard whatever the order. All 16 requests that named the standard first came back with the wrong sign. The untrained base makes the same 16 reversals, so training neither caused the error nor removed it.
- **General ability is unmeasured.** Our fixed 100-question MMLU check could not tell. At 64 tokens, 77 of 100 replies in each arm hit the cap. At 512 tokens the grader counted 48 correct for the base and 52 for the adapter, but it often took the option letter from the reasoning instead of the final answer. [Diagnostic](evidence/general-diagnostic-aggregate.json)

## Use so far

We have run the adapter only on synthetic recordings. We have not tried it on real EEG data or in a researcher's workflow, and nothing here supports clinical use. The scripted fixture shows the same recording with opposite condition orders and a stricter minimum that requires abstention. [Fixture](fixture-demo.json) · `<demo Space link>`

## Reproduce

`<one command that scores base and adapter on the public evaluation data, with its runtime on one H200>`

The recorded Modal replay can be checked on CPU from a clean checkout. [Reproduction instructions](reproduction.md)

## Platforms used

- **Halo** ran the environment, the evaluator and stock LoRA training. Rollouts were served by vLLM in Halo's public inference image.
- **Hugging Face** hosts the pinned Qwen revisions, the adapters, the datasets and this page. Hugging Face Jobs supplied the H200 compute, paid from prepaid credits and measured from the account balance: about $4.09 for the pilot and final experiments, and $2.42 for the holdout in one job on one H200. `<wall time per training run from the job records>`
- **Modal** ran the independent replay of the sealed test on one H200 with a CPU evaluator sidecar, 11 minutes 37 seconds from sandbox start to verified cleanup, excluding image and adapter staging. We used Modal to check the result on a second provider. The workspace reported $0 billed.

## Reuse and limits

The project starts from Halo commit `3a2f14edf675a35eb8330a781918df6909521524`. Qwen3-4B-Instruct-2507 is the base policy, Qwen3-30B-A3B-Instruct-2507 wrote the teacher episodes, and the general check used 100 MMLU test questions. Codex and Claude Code wrote most of the code and the audits; agent trajectories are not attached. [Halo source](https://github.com/whitecircle/halo/tree/3a2f14edf675a35eb8330a781918df6909521524) · [Base model revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) · [Teacher revision](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe) · [MMLU dataset revision](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe)

The results cover one posterior alpha workflow on synthetic recordings. Transfer to real recordings, clinical use and ERP tasks are outside this evaluation.

## Planned final post

We trained Qwen3-4B with Halo to finish an EEG analysis through tools instead of describing it. On 72 new recording pairs under a locked protocol, it solved both requests in 169 of 216 trials, against 76 for the base model. Full results, failure cases and data:

Append the writeup URL when the team lead approves the post.
