# Qwen3-4B learns to finish a tool-based EEG analysis

**Team lead:** @kazumah1

Made for the White Circle Halo Competition, track `ft-hf`. Base model Qwen3-4B-Instruct-2507, trained with Halo's stock LoRA SFT.

An EEG researcher asks for eyes-closed alpha power relative to eyes-open. A tool measures 200 and 50 µV². The requested contrast is +6.02 dB. Reverse the request and the answer becomes −6.02 dB. Require 40 clean seconds per condition on this same recording and the correct action is to abstain. [Three scripted examples](fixture-demo.json)

A downstream program needs a recorded result tied to the right analysis plan. A plausible answer left in chat never enters the results table. We tested whether a small model could carry a request through that final step, including when the evidence was insufficient.

**Under a protocol locked before any model output, fine-tuning more than doubled the pairs solved.** On 72 new recordings, each with two related requests, the adapter solved both requests in 169 of 216 pair trials across three runs, against 76 for the base: +43.1 points, 95% interval +33.8 to +51.9. It reached the correct decision on both requests in 191 pairs, against 80 for the base, close to the 200 the base reached when given a written checklist. It also recorded those decisions through the tool, which the checklist prompt rarely did: that arm earned credit on only 28 pairs.

**If you can change the client, try the checklist first.** In a post hoc replay, a client that submitted the checklist model's JSON verbatim solved 200 of 216 pairs without a reminder. The adapter stayed at 169. Training helped most when the model had to initiate the final tool call itself.

**What if both models get the checklist?** On another 24 recordings, adding it to the same adapter raised pair success from 41 to 59 of 72. With the checklist, the base solved 4 through the tool and 57 when a client submitted its JSON. The adapter solved 59 either way. We cannot distinguish 59 from 57 reliably. [Full four-arm report](evidence/checklist-transfer.json)

The original 53-case sealed test gave a smaller overall gain. Without a reminder the base completed 62 of 159 episodes and the adapter 128. With one reminder the base recovered to 120, so the overall difference of +5.0 points (−7.2 to +17.0) is inconclusive. A client written for this tool's schema can also recover most of the base's missed submissions from its text replies. The adapter is for systems where the model itself has to make the tool call.

[Inspect all 24 pairs from a separate fixed-checkpoint test](pair-explorer.html). Switch between tool submission and JSON recovery to see why the choice of client matters.

## Results

| Test | Base | Adapter | Difference, 95% interval |
| --- | --- | --- | --- |
| Holdout, both requests of a pair solved (72 pairs × 3 runs) | 76 / 216 | 169 / 216 | +43.1 points, +33.8 to +51.9 |
| Holdout, correct decision on both requests, solved or not | 80 / 216 | 191 / 216 | +51.4 points, +41.7 to +60.6 |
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

Stock Halo LoRA SFT, 24 steps, one H200 per run, three adapters with seeds 42, 43 and 44. We paired each adapter with one sampling seed (1042, 1043 and 1044, respectively) at temperature 0.2. This design cannot separate variation due to training from variation due to sampling. Halo's training code stayed unchanged. Our code adds the environment, tools, grader, data pipeline and evaluation harness under `projects/eeg/`. [Recipe](../../../examples/sft/qwen3/qwen3-4b-eeg-lora.yaml)

Before training we compared two tool interfaces on the untrained base. We kept the version in which the model copies the requested amount and unit and the tool converts it, because it solved more cases in both development cohorts (34 to 39 of 48 and 27 to 33 of 40, counting the reminder). Neither difference was conclusive.

## Holdout

We locked the protocol before serving any model: the 72 recording pairs, 24 of each relation, the three adapters, the prompts, a 10-point minimum meaningful effect and the analysis plan. The primary endpoint was the share of pairs where both requests were solved.

| Relation | Base, episodes of 144 | Adapter, episodes of 144 |
| --- | --- | --- |
| Reversed condition order | 81 | 127 |
| Changed minimum | 77 | 107 |
| Reworded or relabeled | 83 | 141 |

Averaged over the three runs, the adapter did better on 49 of the 72 pairs and worse on 5. The gain held in each run, though its size varied: 48, 53 and 68 of 72 pairs solved, against 27, 25 and 24 for the base.

We also tested the base with a fixed checklist written by Claude Code. It reached both correct decisions on 200 of 216 pairs, compared with 191 for LoRA, yet earned credit on only 28. The checklist scored 22.2 points below base on accepted pairs (95% interval −32.4 to −12.0).

A correct decision means the model reached the reference measurement or abstention on the right plan. The checklist often got that far. In 296 individual failures it then wrote the result as text and repeated it after a reminder. An independent regrade of all 1,296 episodes agreed with every grade. LoRA's decision difference against that prompt was −4.2 points (95% interval −10.2 to +1.9). We have no evidence of superior analytical decisions over that prompt.

### What if the client submits the JSON?

We replayed the archived tool calls up to the first text response. If it was a standalone JSON object, the client handed it to the same submission tool without filling in any fields. The tool could reject the object. Once it accepted an answer, the grader counted it even if it was wrong. The client never saw the answer key. This analysis was designed after the original study and used no new model responses.

| Both requests solved, out of 216 | Base | Base + checklist | Adapter |
| --- | ---: | ---: | ---: |
| Native calls with one reminder allowed | 76 | 28 | 169 |
| Native calls before any reminder | 14 | 27 | 169 |
| Native calls or verbatim JSON before any reminder | 31 | 200 | 169 |

The client recovered 295 checklist failures and lost no previous successes, bringing the checklist to 414 of 432 individual requests. On pairs, the adapter trailed the checklist with JSON submission by 14.4 percentage points (95% interval 7.4 to 21.3). That advantage required the checklist. Even when the client supplied missing schema defaults and allowed the reminder, the plain base solved only 79 pairs. The adapter led that control by 41.7 points (95% interval 32.4 to 50.5). We resampled whole recordings within each relation, keeping the three runs together. [Full holdout client replay](evidence/holdout-clients.json)

The 72-recording study is available as aggregates only. The fixed-checkpoint follow-up below includes a reproducible generator and a viewer. The public replay command scores the 53 sealed requests.

## Does one checkpoint work across sampling seeds?

We kept the first adapter (training seed 42, step 24) fixed and generated 24 new synthetic recordings. Before inference we saved the input hashes, the three sampling seeds and the comparison with two JSON clients. Each recording contributed two requests at each seed. Both requests had to pass at the same seed. [Protocol and reproduction](fixed-adapter.md) · [Input checks](evidence/fixed-isolation.json)

| Pairs out of 72 | Base | Adapter | Base + checklist |
| --- | ---: | ---: | ---: |
| Tool accepted both results, reminder allowed | 26 | 55 | 2 |
| Tool accepted both without a reminder | 3 | 55 | 2 |
| Reached both correct decisions | 44 | 69 | 60 |
| Client submitted verbatim JSON, no reminder | 4 | 55 | 60 |
| Client filled missing fields and allowed a reminder | 31 | 55 | 60 |

The adapter gained **40.3 percentage points** over the base on accepted pairs (95% interval +26.4 to +54.2). The difference came from reversing the contrast (8 to 24 of 24) and rewording or relabeling requests (8 to 21). Changing the clean-data minimum was a tie (10 each). In 14 of the adapter's 144 episodes, it exhausted the tool budget on the stricter request. All 14 ended with a rejected submission referring to the wrong task, plan or receipt.

**Changing the client changed the ranking.** When a program submitted the checklist model's JSON verbatim, that combination solved 60 pairs against the adapter's 55. The adapter's difference was −6.9 points (95% interval −20.8 to +6.9). Either approach could do better on new recordings. For a system that can accept JSON from chat, this is a strong baseline to try before training.

[Explore every pair](pair-explorer.html) · [Full report](evidence/fixed-report.json). Pair 09 reverses the request and the answer flips from −2.10 to +2.10 dB. Pair 19 raises the clean-data minimum from 20 to 40 seconds. Look at request B to see how the adapter can reach the correct abstention yet fail to record it.

## Give both models the checklist

We fixed the adapter, the checklist, the evaluator and three sampling seeds before drawing 24 more recordings. Every model saw the same two requests per recording. We ran both prompts on both models. One attempt timed out during the second arm. We discarded the entire attempt and restarted all 12 runs. All 576 episodes in the restart were graded.

| Both requests correct, out of 72 | Base | Adapter | Adapter minus base, 95% interval |
| --- | ---: | ---: | --- |
| Ordinary prompt, tool submission | 44 | 41 | −4.2 points (−23.6 to +15.3) |
| Checklist, tool submission | 4 | 59 | +76.4 points (+61.1 to +90.3) |
| Checklist, tool or verbatim JSON before a reminder | 57 | 59 | +2.8 points (−9.7 to +15.3) |

The ordinary-prompt advantage from the earlier study did not repeat. The checklist improved this adapter by 25.0 points (+16.7 to +31.9). The gain came from the pairs where only the evidence threshold changed. Success rose from 5 to 23 of 24. Rewordings stayed at 15 and reversals at 21. On 18 of 19 requests where the adapter had run out of tool calls after submitting a null plan ID, it succeeded with the checklist. Wrong plans still accounted for 13 of the 14 remaining failed requests.

For a harness that requires the model to call the submission tool, we would use the adapter with the checklist. If the harness can submit JSON, the two models were close here and the larger earlier study favored the checklist client over the ordinary adapter. [Design, failures and replication](checklist-transfer.md)

## Sealed test

We froze 53 held-out cases, the three adapters and the paired sampling seeds before scoring, then ran base and adapter with the same serving configuration three times on an H200. The adapter's large gain is in finishing: success without the reminder rose from 62 to 128 of 159. With the reminder, the base also finishes most episodes, so the overall gain is +5.0 points and the interval includes zero. An independent replay on Modal gave 119 against 135, also with an interval that includes zero. [Abstention breakdown](evidence/sealed-abstention-aggregate.json)

## Could a different client do the same job?

On the 53-case test we replayed the first text reply before the reminder. A client tried to pass a standalone JSON object to the same submission tool. A stricter version copied it verbatim. A second version supplied missing session identifiers, standard status fields and the empty fields required for an abstention. Neither client changed a supplied value or consulted the expected answer. A recorded wrong answer ended the episode.

| Client on the same 159 episodes | Base | Adapter |
| --- | ---: | ---: |
| Original tool, no reminder | 62 | 128 |
| Accept verbatim JSON, no reminder | 69 | 128 |
| Fill missing fields, no reminder | 125 | 128 |
| Fill missing fields, then allow the original reminder if still unrecorded | 134 | 128 |

The verbatim client recovered 7 of the 66 additional successes without a reminder, and the adapter's advantage stayed at +37.1 points (95% recording bootstrap interval +21.1 to +52.8). The client that fills missing fields recovered 63 of 66. It needs code written for this one tool: the session identifiers, the status fields and the abstention format. With it the remaining difference was +1.9 points (−9.6 to +14.0), and −3.8 points (−12.7 to +4.8) with the reminder available. This was a post hoc analysis of saved responses. It tests how a program could handle the same text. It cannot predict how the model would respond to a different prompt.

A team that owns the client and a single fixed tool can write that code and get most of the gain without training. The adapter helps where the model must make a valid tool call itself, for example in an agent harness that passes tool calls through unchanged. [Client results by seed](evidence/text-recovery.json) · [Replay implementation](../../../projects/eeg/evaluation/text_recovery.py)

## What got worse

- **Truncations.** They rose from 0 to 14 of 159 sealed episodes, and 7 to 24 of 432 in the holdout.
- **Abstentions.** On the sealed test, correct clean-window abstentions fell from 15 to 13 of 18 and answerable successes from 85 to 84 of 105. Missing-channel abstentions rose from 14 to 26 of 27. In the holdout, abstentions the evidence did not support rose from 7 to 16.
- **A wording error the base shares.** In a separate development test on synthetic ERP recordings, with a different nine-step adapter, requests phrased "A relative to B" were answered as target minus standard whatever the order. All 16 requests that named the standard first came back with the wrong sign. The untrained base makes the same 16 reversals, so that error was already present in the base.

## Did general knowledge change?

We used the same 100 MMLU questions in four subjects, with 25 per subject. The original free-response diagnostic was inconclusive. At 64 tokens, 77 replies per arm hit the cap. At 512 tokens the grader sometimes took a letter from the reasoning. [Original diagnostic](evidence/general-diagnostic-aggregate.json)

We followed up on the same H200 used for the fixed-adapter study. We constrained greedy decoding to a single choice, A through D, and repeated each question after moving the first two choices to the end. We scored each answer against the original option text.

| Questions correct out of 100 | Base | Seed-42 adapter |
| --- | ---: | ---: |
| Original order | 71 | 72 |
| Rotated order | 67 | 67 |
| Correct in both orders | 59 | 59 |

On the last measure one question improved and one got worse. Each model changed its selected answer on 28 questions after the rotation. The small difference between models gives little reason to prefer one on this sample. The order sensitivity and forced format limit what we can infer about broader abilities. [Subject breakdown](evidence/forced-choice.json)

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
- **Hugging Face** hosted the pinned Qwen revisions. Jobs provided H200 compute for teacher generation, training and evaluation. The seed-42 job took 121.5 seconds, including 49.18 seconds in the trainer. The combined job for seeds 43 and 44 took 205.0 seconds running serially on one H200. The account showed about $4.09 in prepaid credits for the pilot and final experiments, $0.50 for paired development and $2.42 for the holdout. For the fixed-checkpoint study, one protected H200 served 432 tool-use episodes and the 400 forced choices. The local CPU ran the Halo evaluator. The prepaid balance fell by about $2.09 over the roughly 24-minute allocation. The workloads overlapped during the first sampling run, so we draw no speed conclusions. The four-arm study used a separate protected H200 and local evaluator. Two startup failures cost no credits. A timed-out run used about $3.01. The complete restart took about 22 minutes and the prepaid balance fell by about $1.92 including the later adjustment.
- **Modal** ran the independent replay of the sealed test on one H200 with a CPU evaluator sidecar, 11 minutes 37 seconds from sandbox start to verified cleanup, excluding image and adapter staging. We used Modal to check the result on a second provider. The workspace reported $0 billed.

## Reuse and limits

The project starts from Halo commit `3a2f14edf675a35eb8330a781918df6909521524`. Qwen3-4B-Instruct-2507 is the base policy, Qwen3-30B-A3B-Instruct-2507 wrote the teacher episodes, and the general check used 100 MMLU test questions. Codex, Claude Code and Devin contributed code and audits. We omitted coding sessions because they contain private task data. [Halo source](https://github.com/whitecircle/halo/tree/3a2f14edf675a35eb8330a781918df6909521524) · [Base model revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) · [Teacher revision](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe) · [MMLU dataset revision](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe)

The results cover one posterior alpha workflow on synthetic recordings. Transfer to real recordings, clinical use and ERP tasks are outside this evaluation.
