# When a checklist is not enough for EEG analysis

**Team lead:** @kazumah1
White Circle Halo Competition · ft-hf · Development study
[Interactive article](space/index.html) · [Judge command](JUDGE.md) · [Interactive results](explorer.html) · [Reproduction](REPRODUCE.md) · [Artifact descriptions](CARDS.md) · [Research files](RESEARCH.md)

A request for 20 seconds of clean EEG asks for ten two-second windows. A request for 20 clean windows needs twice as much data. An agent can submit a perfectly formatted result for the wrong minimum. A client that forwards its answer cannot correct that mistake.

Our [previous comparison](../release/checklist-transfer.md) left the value of training open. The original adapter completed 59 of 72 paired trials with a checklist. The base model with the same checklist and software that submitted its JSON completed 57. The uncertainty interval included zero.

We trained a second Qwen3-4B adapter on scripted demonstrations that vary the direction, channels, signal quality and units of the request. **On 24 new synthetic recordings, the new adapter completed 69 of 72 paired trials through the tools. The original completed 59 and the checklist model with JSON recovery completed 53.** On a separate challenge with 40 previously unused people, the counts were 119, 85 and 62 out of 120. The model chooses how to use the tools. The tools process the signal.

## How far does that claim travel?

On [24 people recorded in Leipzig](LEMON.md), the submitted model completed 72/72 pairs, compared with 46/72 for base with JSON recovery and 71/72 for the first adapter. In [three passes with the same tools](NATIVE_COMPARE.md), GPT-5.4 and the submitted model both completed 69/72 synthetic pairs. They missed different items. On separately written requests, GPT completed 22/24 against 21/24 in one matched panel pass. Hosted decoding differed. This small comparison offers context, not statistical equivalence.

Taking the tools away exposed a problem. In the [table experiment](DIRECT_RESULTS.md), a separately trained model learned to flag missing evidence but rarely got the arithmetic right. [Explore the 72 paired tables](space/tables.html) or [regrade the answers](DIRECT_REPRODUCE.md).

What if the model writes the calculation once for everyone? We trained a [separate query adapter](PROGRAM_RESULTS.md) to write SQL and tested its answers against hidden records. It passed 141/144 synthetic pair trials, then failed all 180 recorded pair trials. A query could run and silently return no rows because the feature label was wrong. [Walk through one pair](space/queries.html), [reproduce the experiment](PROGRAM_REPRODUCE.md) or read the [follow-up design](VARIED.md) and [overlap audit](VARIED_AUDIT.md). These studies use different adapters. The judge command scores the tool model.

### The cheapest fix for an empty result

For the [follow-up](VARIED_RESULTS.md), we gave every model all valid column labels, including distractors. The first query adapter then passed all 180 previously failed pair trials. Untuned Qwen with the same labels and a worked example passed eight. On 48 new synthetic pairs **without** a label list, more varied training raised the first adapter’s 96/144 to 141/144. With the list, a [simple parser](LABEL_BASELINE.md) recovered every requested setting on those new pairs. A form or rules can be enough for a fixed workflow.

To test less predictable wording we froze the parser and adapters, then gave them [48 new pairs written by three independent AI agents](NOTES_RESULTS.md). With the same inventory, the parser solved 26. The varied adapter solved 45 and the first solved 47 in each of three passes. In one failure the first adapter calculated every number correctly but applied the wrong tolerance to the answer.

The [Ministral 3B replication](MINISTRAL_RESULTS.md) used the same varied training data. It solved 48/48 named pairs without the list, but only 24/60 recorded pairs. Adding labels changed those scores to 45/48 and 60/60. These are one-pass diagnostics on previously seen panels.

## What counted

Each trial asks two questions about the same recording. Both must pass in the same run. On human recordings the second question reverses the comparison. For example, if the measured ratio is +3 dB for eyes closed relative to eyes open, the reverse should be −3 dB. If there is too little clean signal, both requests should return supported abstentions.

We held the checklist, tool contract, base revision, inference settings and sampling seeds fixed across the three models. Native success requires the model to call the submission tool. The practical comparator also accepts the base model's first standalone JSON unchanged before a reminder. We replayed those responses offline. A stronger exploratory client fills missing IDs and schema defaults, then falls back to the native result if it cannot record the text. Neither client consults labels.

| Checklist on every model | Base through tools | Base with first JSON | Base with defaults and fallback | Original through tools | New through tools | New by seed |
|---|---:|---:|---:|---:|---:|---|
| [Fresh synthetic](results/synthetic.json) | 7/72 | 53/72 | 53/72 | 59/72 | **69/72** | 23, 23, 23 |
| [Public EEG](results/real.json) | 1/72 | 42/72 | 43/72 | 46/72 | **72/72** | 24, 24, 24 |
| [Same people, filtered](results/filtered.json) | 3/72 | 47/72 | 48/72 | 53/72 | **70/72** | 22, 24, 24 |
| [MPI-LEMON](results/lemon.json) | 12/72 | 46/72 | 46/72 | 71/72 | **72/72** | 24, 24, 24 |
| [Balanced EEG](results/balanced.json) | 5/120 | 62/120 | 64/120 | 85/120 | **119/120** | 40, 39, 40 |

| Paired difference in percentage points, with 95% interval | New minus original | New minus base with first JSON |
|---|---:|---:|
| Fresh synthetic | +13.9 [2.8, 25.0] | +22.2 [8.3, 36.1] |
| Public EEG | +36.1 [19.4, 52.8] | +41.7 [26.4, 56.9] |
| Same people, filtered | +23.6 [8.3, 40.3] | +31.9 [13.9, 51.4] |
| MPI-LEMON | +1.4 [0.0, 4.2] | +36.1 [16.7, 55.6] |
| Balanced EEG | +28.3 [16.7, 40.8] | +47.5 [34.2, 61.7] |

Each recording contributes the mean of three matched differences. We resampled recordings or people 10,000 times, within synthetic relation or balanced outcome group where applicable. These percentile intervals describe variation across recordings for fixed weights. They exclude training-seed uncertainty and have no multiple-comparison correction. On the primary synthetic comparison, only five recordings improved over the original, one got worse and 18 tied. The independent sample is small.

With the ordinary prompt, native pair counts on fresh synthetic data were 32 for base, 40 for the original and 66 for the new adapter. On unfiltered human recordings they were 5, 13 and 72. The filtered and balanced panels only used the checklist. No panel was added to the original sealed evaluation.

## Could better formatting explain the gain?

We matched each seed and recording after scoring. A gain means the submitted adapter passed through tools where base with JSON recovery failed. The middle column counts gains where the adapter committed both correct plans and the base did not. Losses are the reverse comparison on completion.

| Recording panel | Gains | Gains with a corrected plan | Losses |
|---|---:|---:|---:|
| Synthetic | 16 | 15 | 0 |
| Public EEG | 30 | 16 | 0 |
| Same people, filtered | 25 | 15 | 2 |
| Balanced EEG | 58 | 39 | 1 |
| New wording | 10 | 9 | 0 |

In 15 of the 16 synthetic gains, forwarding a differently formatted final answer would still leave the base with a wrong plan. One gain came after both models chose both plans correctly. The same distinction held for nine of the ten gains on new wording. This post hoc breakdown describes observed traces. It cannot tell us whether another prompt or a program that rewrites plans would close the gap.

Recompute from the checkout root with the following command in Bash.

```bash
python -m projects.eeg.transfer_study.plan_gains agent-docs/eeg/transfer-study/results/{synthetic,real,filtered,balanced,blind}.json
```

## What changed in the failures

| With checklist, individual requests | Original wrong minimum | New wrong minimum | New correct plan | New correct numerical results | New correct abstentions |
|---|---:|---:|---:|---:|---:|
| Fresh synthetic | 12 | 0 | 141/144 | 117/120 | 24/24 |
| Public EEG | 21 | 0 | 144/144 | 30/30 | 114/114 |
| Same people, filtered | 20 | 0 | 144/144 | 47/48 | 95/96 |
| Balanced EEG | 43 | 0 | 240/240 | 119/120 | 120/120 |

On the balanced panel the original committed the correct plan on both questions in 95 of 120 trials. The new adapter did so in 120. It missed one submission after a unit error. The JSON client recovered 81 of 120 measurements and 63 of 120 abstentions for the base model. An agent that always abstains could get at most half the pairs, even with a correct explanation for every abstention.

**Reversals remain a weakness.** On the synthetic pairs that reverse direction the new adapter scored 21/24 against 22/24 for the original. The same request failed on all three seeds. It named eyes closed as the reference. The model used eyes closed as the numerator and returned the opposite contrast. On pairs that changed the threshold, the scores were 24/24 against 23/24. On pairs preserving the requested analysis they were 24/24 against 14/24. The gain is concentrated in the last group.

## What real recordings add

The first 24 people in [PhysioNet EEGMMIDB v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/) contributed their first minute of eyes-open and eyes-closed baseline EEG. Only five had enough clean data under their assigned protocol. All five used O1 and O2. A result dominated by abstention could overstate measurement ability.

We kept those results, repeated the analysis after filtering, and checked reference coverage across all 109 participants. The table counts people who qualify for a numerical contrast after conversion to 250 Hz.

| Channels | Minimum clean windows | No added filtering | 1–40 Hz filter |
|---|---:|---:|---:|
| O1, O2 | 10 | 15/109 | 32/109 |
| O1, O2 | 20 | 13/109 | 24/109 |
| O1, O2, P3, P4 | 10 | 12/109 | 30/109 |
| O1, O2, P3, P4 | 20 | 10/109 | 22/109 |

The protocol also requires at least half of the 30 windows in each state. Comparing 160 Hz with 250 Hz changed eligibility in six of 872 repeated checks across five people, all from eligible to ineligible. None changed in the assigned first-24 analyses. The coverage survey measures the signal processing pipeline. It does not give us 109 participants with model scores.

For the [balanced follow-up](BALANCED.md) we selected 20 other people who passed at both sampling rates under both regions and 20 who failed both. This selection used filtered QC, independent of model outcomes. We used four new question formats and fixed the minimum at ten windows. This panel tests transfer to other people under one threshold. It cannot show threshold generalization by itself or estimate natural prevalence. All human recordings come from a single dataset. These are tests of a tool workflow, with no clinical interpretation.

## Training and general checks

The [design](PROTOCOL.md) fixed one candidate before scoring. The new rank-64 adapter started from base, used 128 scripted demonstrations, 16 validation examples, training seed 42 and 64 updates. The original used 35 training examples and 24 updates. Teacher, wording, examples and training duration changed together. We cannot identify which change caused the improvement. The models share a tool vocabulary. [Input checks](isolation.json) found no exact overlap on the indexed fields. The largest word-set Jaccard between a new demonstration and an evaluation goal was 0.4325 or less. This check cannot rule out conceptual similarity.

| Unforced response check | Base | Original | New |
|---|---:|---:|---:|
| MMLU, exact letter | 70/100 | 70/100 | 71/100 |
| Unrelated tool and exact arguments | 24/24 | 24/24 | 24/24 |
| Code rearrangement, exact output | 1/24 | 0/24 | 0/24 |
| Arithmetic, integer only | 0/24 | 0/24 | 0/24 |
| Arithmetic repeat, final line accepted | 24/24 | 24/24 | 23/24 |

The first four rows use [strict scoring](unforced.json). The last row is [a post hoc diagnostic](arithmetic.json) on a [separate repeat](repeat.json). All models tended to explain instead of returning only an integer. The code-rearrangement task exposed poor instruction following across models. The limited screen cannot rule out general regressions. Separately, [constrained one-letter generation](forced-choice.json) gave 63/100 correct in both choice orders for the candidate and 59/100 for base, using the same MMLU questions.

## Platforms used

OpenRouter routed 3,168 synthetic-only calls to GPT-5.4 and Claude Sonnet 4.6. Reported usage was $13.71 across direct answers and plans (1,440 calls), tool conversations (960) and query generation (768). Hosted controls test how much a larger model can do with the same information. No human EEG or derived participant tables went to OpenRouter.

Modal ran the earlier sealed replay on one H200 with a separate CPU evaluator for 11 minutes 37 seconds at $0 billed. The submitted transfer run used Hugging Face Jobs.

The prepaid Hugging Face balance fell by about $9.34 during the additional recording, table, SQL and single-pass replication studies. This is an account change across overlapping runs. Hugging Face Jobs supplied the H200 for Halo SFT and protected vLLM inference. The private training bucket held synthetic training inputs and weights. Training took 102.3 seconds inside the trainer. The initial transfer study used about $5.34 in prepaid credits. Replication, wording and follow-up diagnostics used about $3.34 more. Local Docker ran the evaluator and regraded the archives. CPU preprocessing used MNE, NumPy and SciPy. See the [execution log summary, data credit and commands](REPRODUCE.md). The fixed seed-42 adapter is the submission candidate. The previously reported sealed outcomes belong only to the original adapters.

## Replication and wording

The submitted adapter stayed fixed at training seed 42. Two more Halo training runs with seeds 43 and 44 completed **62/72 and 72/72** pairs on the original synthetic recordings. We reused the archived controls. On a separately frozen challenge with 24 new synthetic recordings and 48 reworded requests, seed 42 completed **65/72**, the base with JSON recovery 55/72 and the earlier adapter 63/72. Both adapters chose both plans correctly on 66/72 paired trials. This is evidence of transfer beyond the original wording, with little separation between adapters.

See the [training runs and general checks](REPLICATION.md), [wording design, uncertainty and failures](BLIND.md) and [regrade commands](JUDGE.md). A rule-based parser recovered all 48 plans in the designed wording challenge. It covered none of the primary synthetic or balanced requests. For a fixed lab form, validating explicit fields can be simpler.

## Recombining protocol settings

Two [additional adapters](PARITY.md) trained on complementary halves of the protocol settings. With the checklist, they solved 96/96 held-out and 96/96 familiar requests. Base solved 12/96 through tools and 92/96 with JSON recovery. Without the checklist, the two adapters succeeded on 96/96 held-out requests and 96/96 familiar ones. On this shorter prompt the base scored 12/96 with first-response JSON recovery alone and 63/96 when reminders were allowed. Both adapters finished every request without reminders. The short prompt was a follow-up on the same 16 supported recordings. These are request counts. The primary result counts pairs. [Offline regrade](PARITY_REPLAY.md).
