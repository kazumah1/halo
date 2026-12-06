# Teaching a model to complete an EEG analysis through Halo

Private draft for the White Circle Halo Competition.

Team lead: @kazumah1

## The task

We built a Halo environment that asks a model to compare posterior alpha power between two conditions in a synthetic EEG recording. The request fixes the condition order, region of interest, evidence minimum, and treatment of supplied flags. The recording metadata supplies the condition codes. The model uses tools to inspect the recording, check quality, commit its plan, and submit an ordered contrast or an evidence-backed abstention.

The tools process the signal and compute the contrast. The model's role is to choose and execute the analysis requested in the goal. A deterministic grader checks the committed plan, measurement, units, reason for abstaining, and receipt. A separate implementation recomputes the expected outcomes from the saved recordings.

## What development showed

We compared two tool interfaces on the same untrained Qwen base model with one sample per case. We chose v4 because the policy reads the requested amount and unit and the tool performs the conversion. Counting responses recovered by the submission prompt, the original cohort went from 34 to 39 solves out of 48, with 8 gains and 3 losses (paired sign-test p = 0.23). The minimum-count cohort went from 27 to 33 out of 40, with 12 gains and 6 losses (p = 0.24). The paired evidence leaves uncertainty in both cohorts.

Without the recovery prompt, v4 solved 15 of 48 original cases and 19 of 40 minimum-count cases, compared with 28 and 26 under v3. Many v4 responses wrote the result as text after measurement or quality control. The training comparison holds the interface fixed and reports direct submissions separately.

We kept v4 fixed for training. The synthetic training set includes matched requests where the minimum determines whether a contrast can be reported. Each teacher example had to replay in a fresh environment and earn an accepted grade. The revised raw teacher batch yielded 38 eligible rows and fell one short of its quality-control coverage requirement. We added two separately labeled projections from correct teacher episodes by removing the prose attached to each final QC submission and retaining its tool call and response. The resulting dataset held 35 training and five validation rows. [Dataset card](dataset-card-draft.md)

In a fresh matched development run, the seed-42 LoRA raised overall success from 38 of 48 to 42 of 48 on the original cohort and from 33 of 40 to 34 of 40 on the supplemental cohort. Both 95% recording-clustered intervals include zero. Success without the recovery prompt rose from 8 to 42 and from 16 to 34. This measures completion without the prompt. Correct abstentions on the supplemental cohort fell from 8 of 10 to 4 of 10. In the failed trained cases, the model submitted a null plan ID and the quality-control receipt after the measurement tool had already returned the committed plan's abstention.

## Sealed evaluation

We froze 53 held-out cases, training seeds 42, 43 and 44, paired sampling seeds and all three step-24 checkpoint receipts before scoring. We compared the same base and adapter serving configuration across three repetitions on an H200. The base solved 120 of 159 episodes (75.5%) and LoRA solved 128 (80.5%). The 95% recording-clustered interval for the paired +5.0-point difference was −7.2 to +17.0 points. The counts across the repetitions were 38 to 43, 42 to 44, and 40 to 41 of 53. [Sealed aggregate](evidence/sealed-aggregate.json)

Success without the recovery prompt rose from 62 to 128 of 159 episodes. The 95% recording-clustered interval for this +41.5-point difference was +25.3 to +57.1 points. The LoRA made more correct abstentions overall (35 to 44 of 54), driven by ROI-channel cases. Correct clean-window abstentions fell from 15 to 13 of 18, and correct answerable episodes fell from 85 to 84 of 105. Truncations rose from 0 to 14 of 159. These results support a gain in completing tool submissions without recovery. The overall accuracy gain is uncertain. [Abstention breakdown](evidence/sealed-abstention-aggregate.json)

The fixed MMLU diagnostic could not determine whether general capability changed. At 64 tokens, 77 of 100 replies in each arm hit the cap. At 512 tokens the native grader counted 48 correct for the base and 52 for the seed-42 adapter. An independent audit found that the grader often picked an option letter from the reasoning ahead of the stated final answer. We retain both preregistered results in the evidence archive. [General-capability diagnostic](evidence/general-diagnostic-aggregate.json)

## Exploratory ERP contrast-order test

A separate development experiment tested whether an EEG request could reverse a reported sign. We used a fixed-order seed-42 adapter trained for nine updates. The sealed spectral evaluation above used three 24-update adapters. On each of 16 fresh answerable ERP recordings, we crossed both contrast directions with the phrases “minus” and “relative to”, holding the rest of the ORDER request, signal, tool interface and sampling seed fixed. Each goal had an independently calculated signed reference value.

With “minus”, all 32 plans used the requested order and passed. With “relative to”, the model computed target minus standard on all 32 requests. It passed all 16 target-first requests and reported the opposite sign on all 16 standard-first requests. The grader rejected all 16 reversals. This identifies a direction-specific failure on synthetic recordings under one template and one matched draw per recording. The study used a single trained checkpoint and therefore cannot attribute the error to post-training.

## Demonstration and reproduction

The analytical fixture shows the same recording with opposite contrast orders and a stricter minimum that requires abstention. It comes from a scripted controller. The one-node command has passed offline input checks, and its live GPU replay is pending. [Analytical fixture](fixture-demo.json) · [Reproduction instructions](reproduction.md)

We repeated the same 53 cases and the three paired repetitions on a separate Modal H200 with a CPU evaluator sidecar. The base solved 119 of 159 episodes and LoRA solved 135. The 95% recording-clustered interval for the paired +10.1-point difference was −2.0 to +22.0 points. The LoRA score moved by seven episodes between runs, or 4.4 percentage points. Both intervals include zero. Success without the recovery prompt rose from 58 to 135 of 159 on Modal, and correct ROI-channel abstentions rose from 12 to 27 of 27. We report the runs separately. The Modal replay took 11 minutes 37 seconds from sandbox creation through verified cleanup. The timing excludes image and adapter staging. [Modal replay aggregate](evidence/modal-replay/report.json)

## Platforms used

- Halo ran the environments, evaluator and stock LoRA training. The rollout server used vLLM in Halo's public inference image.
- Hugging Face hosts the pinned Qwen revisions and provided prepaid H200 Jobs compute. The pilot and final experiments together used about $4.09 in credits, measured from the account balance.
- Modal provided the independent H200 replay with a CPU evaluator sidecar. The workspace reported $0 billed.
- The pinned public Halo evaluator image also ran the local scripted fixtures and independent regression tests.

## Reuse and limits

The project starts from Halo commit `3a2f14edf675a35eb8330a781918df6909521524`. Qwen3-4B-Instruct-2507 is the base policy, Qwen3-30B-A3B-Instruct-2507 generated teacher episodes, and the off-domain diagnostic used 100 questions from the MMLU test split. [Halo source](https://github.com/whitecircle/halo/tree/3a2f14edf675a35eb8330a781918df6909521524) · [Base model revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) · [Teacher revision](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe) · [MMLU dataset revision](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe)

The signals are generated for the benchmark. The results concern one posterior alpha workflow on synthetic recordings. Clinical use, transfer to real recordings, and improvement on ERP tasks are outside this evaluation.

## Planned final post

On 53 synthetic EEG cases across three matched runs, fine-tuning raised success without a submission reminder from 62/159 to 128/159. Overall success went from 120/159 to 128/159, with uncertainty spanning zero. Our writeup includes the methods, replication and failure cases.

Append the approved writeup URL when the participant authorizes the post.
