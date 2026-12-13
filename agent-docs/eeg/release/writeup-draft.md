# Qwen3-4B learns to finish a tool-based EEG analysis

**Team lead:** @kazumah1

Draft for the White Circle Halo Competition, track `ft-hf`. Base model Qwen3-4B-Instruct-2507, trained with Halo's stock LoRA SFT.

An EEG researcher asks for eyes-closed alpha power relative to eyes-open. A tool measures 200 and 50 µV². The requested contrast is +6.02 dB. Reverse the request and the answer becomes −6.02 dB. Require 40 clean seconds per condition on this same recording and the correct action is to abstain. [Three scripted examples](fixture-demo.json)

A downstream program needs a recorded result tied to the right analysis plan. A plausible answer left in chat never enters the results table. We tested whether a small model could carry a request through that final step, including when the evidence was insufficient.

**The clearest gain was completion without a reminder.** On 53 synthetic requests across three repetitions, Qwen3-4B completed 62 of 159 episodes correctly without a reminder. After Halo fine-tuning it completed 128. When a reminder was allowed, the base recovered to 120 and the trained model stayed at 128. The overall difference of +5.0 percentage points has a 95% interval from −7.2 to +17.0. We cannot establish an overall gain on this set.

A separate test required two related requests on the same recording to succeed. The model went from 76 to 169 successful pairs out of 216. A checklist control shows why it matters to distinguish deciding correctly from recording the result.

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

We wanted to change a single instruction on the same recording and check both the computation and the recorded evidence. A synthetic setup lets us do that under controlled conditions.

- **Exact answers.** The recordings are synthetic, so every case has a known correct outcome, including cases where the right answer is to abstain: too few clean windows, a missing channel in the region, missing metadata, or power too close to call.
- **Independent grading.** A deterministic grader checks the committed plan, the value, the units, the abstention reason and the receipt. Separate code recomputes the expected outcome from the saved recording.
- **Paired requests.** The holdout pairs two requests on one recording. Reversing the condition order must flip the sign. Changing only the minimum must switch between reporting and abstaining. Rewording the request or relabeling the condition codes must not change the answer. A model that always reports the same answer cannot pass a reversal or threshold pair.
- **One reminder.** If the model stops without submitting, the harness sends one reminder. We count success both ways, because some clients stop after the first text response.
- **Fresh items.** The generator in `projects/eeg/generation/` makes new recordings and requests from a seed. [Generate and verify a fresh split](reproduction.md#generate-fresh-requests)

## Data

The demonstration set has 40 rows. Qwen3-30B-A3B-Instruct-2507 wrote candidate episodes as a teacher. A row was kept only if it replayed call for call in a fresh environment and earned a full grade from the production grader, with no tool errors and no reminder. That gave 38 rows. Two more came from correct teacher episodes with the prose after the final quality-control submission removed, tool calls unchanged, and both are labeled as edited. Halo trained on 35 rows and validated on 5 from separate training lineages. [Dataset card](dataset-card-draft.md)

We did not vary the training set size. In the holdout, the base model reached the correct decision in 246 of 432 episodes but submitted correctly without the reminder in only 95. The adapter reached it in 398 and submitted every success without the reminder.

The evaluation cases were kept apart from the training rows. Every training task was checked against the evaluation cohorts for shared task IDs, signal bytes, seeds, scale- and sign-invariant signal fingerprints, normalized request text and recordings, and for wording reserved for evaluation. Sixteen training tasks whose normalized request matched a development case were dropped. A separate custodian found no exact overlap on those checks between the 40 rows and the 53 sealed cases, which the generator made in a separate workspace. The 72 holdout recordings were generated after training, and the holdout lock includes an isolation receipt against the training export.

After scoring, we compared each evaluation goal with every exported goal, including validation. We lowercased and collapsed whitespace, removed the recording handle and used Python's character-level `SequenceMatcher` with `autojunk=False`. Eight of 53 goals reached 0.90 similarity. Excluding those eight left 45 requests. Without a reminder, base solved 48 and LoRA solved 104 of 135 episodes. With recovery, the counts were 100 and 104. This sensitivity check measures wording overlap. It cannot rule out all forms of contamination. [All five thresholds](evidence/wording-overlap.json)

## Training

Stock Halo LoRA SFT, 24 steps, one H200 per run, three adapters with seeds 42, 43 and 44. We paired each adapter with one sampling seed (1042, 1043 and 1044, respectively) at temperature 0.2. This design cannot separate variation due to training from variation due to sampling. We changed no Halo training code. Our code adds the environment, tools, grader, data pipeline and evaluation harness under `projects/eeg/`. [Recipe](../../../examples/sft/qwen3/qwen3-4b-eeg-lora.yaml)

Before training we compared two tool interfaces on the untrained base. We kept the version in which the model copies the requested amount and unit and the tool converts it, because it solved more cases in both development cohorts (34 to 39 of 48 and 27 to 33 of 40, counting the reminder). Neither difference was conclusive.

## Holdout

We locked the protocol before serving any model: the 72 recording pairs, 24 of each relation, the three adapters, the prompts, a 10-point minimum meaningful effect and the analysis plan. The primary endpoint was the share of pairs where both requests were solved.

| Relation | Base, episodes of 144 | Adapter, episodes of 144 |
| --- | --- | --- |
| Reversed condition order | 81 | 127 |
| Changed minimum | 77 | 107 |
| Reworded or relabeled | 83 | 141 |

Averaged over the three runs, the adapter did better on 49 of the 72 pairs and worse on 5. The gain held in each run, though its size varied: 48, 53 and 68 of 72 pairs solved, against 27, 25 and 24 for the base.

We also tested the base with a fixed checklist written by Claude Code. It reached both correct decisions on 200 of 216 pairs, compared with 191 for LoRA, yet earned credit on only 28. The checklist scored 22.2 points below base on accepted pairs (95% interval −32.4 to −12.0). The report's automated label describes the lack of a gain but misses the size of this loss.

A correct decision means the model reached the reference measurement or abstention on the right plan. The checklist often got that far. In 296 individual failures it then wrote the result as text and repeated it after a reminder. An independent regrade of all 1,296 episodes agreed with every grade. In a follow-up inspection, 295 of those 296 text objects would have passed if submitted. A workflow that accepts text directly could favor the checklist. LoRA's decision difference against that prompt was −4.2 points (95% interval −10.2 to +1.9). We have no evidence of superior analytical decisions over that prompt.

These 72 recordings support a separate aggregate analysis. The replay command scores the original 53 requests.

## Sealed test

We froze 53 held-out cases, the three adapters and the paired sampling seeds before scoring, then ran base and adapter with the same serving configuration three times on an H200. The adapter's large gain is in finishing: success without the reminder rose from 62 to 128 of 159. With the reminder, the base also finishes most episodes, so the overall gain is +5.0 points and the interval includes zero. An independent replay on Modal gave 119 against 135, also with an interval that includes zero. [Abstention breakdown](evidence/sealed-abstention-aggregate.json)

## What got worse

- **Truncations.** They rose from 0 to 14 of 159 sealed episodes, and 7 to 24 of 432 in the holdout.
- **Abstentions.** On the sealed test, correct clean-window abstentions fell from 15 to 13 of 18 and answerable successes from 85 to 84 of 105. Missing-channel abstentions rose from 14 to 26 of 27. In the holdout, abstentions the evidence did not support rose from 7 to 16.
- **A wording error the base shares.** In a separate development test on synthetic ERP recordings, with a different nine-step adapter, requests phrased "A relative to B" were answered as target minus standard whatever the order. All 16 requests that named the standard first came back with the wrong sign. The untrained base makes the same 16 reversals, so that error was already present in the base.
- **General ability remains uncertain.** Our fixed 100-question MMLU check could not tell. At 64 tokens, 77 of 100 replies in each arm hit the cap. At 512 tokens the grader counted 48 correct for the base and 52 for the adapter, but it often took the option letter from the reasoning instead of the final answer. [Diagnostic](evidence/general-diagnostic-aggregate.json)

## Use so far

We have run the adapter only on synthetic recordings. We have not tried it on real EEG data or in a researcher's workflow, and nothing here supports clinical use. The scripted fixture shows the same recording with opposite condition orders and a stricter minimum that requires abstention. [Fixture](fixture-demo.json)

## Reproduce

The paired evaluator takes two pinned Hugging Face revisions and a new scratch directory on an NVIDIA Docker host.

```bash
python3 -m projects.eeg.halo.release_eval --model "$MODEL_REV" --evaluation "$EVAL_REV" --scratch "$SCRATCH"
```

The clean-clone check passed with staged inputs. Public download and live one-node GPU timing are pending.

The recorded Modal replay can be checked on CPU from a clean checkout. [Reproduction instructions](reproduction.md)

## Platforms used

- **Halo** ran the environment, the evaluator and stock LoRA training. Rollouts were served by vLLM in Halo's public inference image.
- **Hugging Face** hosted the pinned Qwen revisions. Jobs provided H200 compute for teacher generation, training and evaluation. The seed-42 job took 121.5 seconds, including 49.18 seconds in the trainer. The combined job for seeds 43 and 44 took 205.0 seconds running serially on one H200. The account showed about $4.09 in prepaid credits for the pilot and final experiments, $0.50 for paired development and $2.42 for the holdout.
- **Modal** ran the independent replay of the sealed test on one H200 with a CPU evaluator sidecar, 11 minutes 37 seconds from sandbox start to verified cleanup, excluding image and adapter staging. We used Modal to check the result on a second provider. The workspace reported $0 billed.

## Reuse and limits

The project starts from Halo commit `3a2f14edf675a35eb8330a781918df6909521524`. Qwen3-4B-Instruct-2507 is the base policy, Qwen3-30B-A3B-Instruct-2507 wrote the teacher episodes, and the general check used 100 MMLU test questions. Codex and Claude Code wrote most of the code and the audits; we omitted coding sessions because they contain private task data. [Halo source](https://github.com/whitecircle/halo/tree/3a2f14edf675a35eb8330a781918df6909521524) · [Base model revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) · [Teacher revision](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe) · [MMLU dataset revision](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe)

The results cover one posterior alpha workflow on synthetic recordings. Transfer to real recordings, clinical use and ERP tasks are outside this evaluation.

## Planned final post

We trained Qwen3-4B with Halo to finish an EEG analysis through tools instead of describing it. On 72 new recording pairs under a locked protocol, it solved both requests in 169 of 216 trials, against 76 for the base model. Full results, failure cases and data:

Append the writeup URL when the team lead approves the post.
