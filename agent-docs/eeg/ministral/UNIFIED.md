# One adapter for the paired EEG tasks

## Decision before evaluating

Seed 42 is the sole primary model. Seed 73 is a replication with independent initialization and shuffle, never a replacement. We train from the pinned Ministral 3B base with Halo. Each run produces one rank-64 LoRA adapter. Inference uses one set of weights throughout with no model selection, new tools, repairs or routing.

[The training generator](../../../projects/eeg/lab/unified_fit.py) combines the previous 1,024 balanced and 1,024 mixed examples with 896 new analysis requests and 128 additional everyday tasks. The new quartets vary sign, list order, study background, signed voltage instructions and label length. Some omit lists. We give priority to the requested subtraction direction in the shared instructions. The total is 2,816 analysis examples and 256 other examples. Validation uses the same 64 held-back prompts as before. No peak percentage power change or peak interval target appears. We keep duplicate practice examples. We use 768 updates, one epoch, a learning rate of 0.00007 and the same frozen base. The [training fingerprints](../../../projects/eeg/lab/unified_lock.json) bind both seeds.

All previous tests are development diagnostics. We designed this recipe after observing those errors, including study labels and subtraction language. Compare the same original, imagery, visual, auditory and general checks, the initial study, fixed-name, language, context and joint tests. Use the original seeds and count every failure. Test generalization on a new panel from a separate writer who has task specifications but no repository or previous examples. Compare both seeds and all four earlier fits. Freeze the panel before generating any answers to it. No fit selection after results.

The audit uses eighths for synthetic signal values throughout, matching the earlier paired study. On a generated audit table with decimal tenths, a mathematically tied peak was positive by a floating-point residual. The positive fraction was 1 instead of 2/3. This remains a limitation for nearly equal floating-point measurements in practice.

## New comparison fixed before generating answers

The independent AI writer received a parameter schedule, the schema conventions and the requirement to reverse subtraction while keeping mention order fixed. [The final questions](../../../projects/eeg/lab/unified_voice.json) have 96 new names and 16 pairs of subtraction wordings with three scenarios per pair. Wording patterns can overlap earlier examples. The new panel tests new combinations in a shared schema. It cannot establish performance on arbitrary SQL or on new biological findings.

For each of 48 scenarios we cross both directions with both list orders and no list, for a per-person contrast and one paired group statistic. Each model has 1,728 requests across the same three decoding seeds, 1042 through 1044. Every query must return the specified values on four synthetic tables including zero and one complete pair. The primary endpoint requires all twelve queries to pass at one decoding seed. Secondary endpoints include the eight listed queries only, the four without an inventory, breakdowns by statistic and the effect of a list swap. Failure to finish counts as a miss.

The primary contrast is the fixed seed-42 unified fit versus balanced, which led the preceding joint test. Use the paired percentile bootstrap over the 16 wording pairs with all their scenarios and sampling seeds together. The 144 blocks are dependent. Report the second fit, no-list, language and mixed comparisons descriptively. Include the repeated recording and general checks even where the new model loses. [Input fingerprints](../../../projects/eeg/lab/unified_panel_lock.json) · [Evaluation](../../../projects/eeg/lab/unified_panel.py)

## Overlap check before seeing any new model results

The [audit](unified-overlap.json) removes the shared instructions and inventory, then masks the two condition names by order of mention. The 3,072 training rows have 2,990 distinct full prompts and 1,386 distinct EEG analyst questions without lists. None of the 192 fresh analyst questions matches a training or validation question. The largest three-word Jaccard similarity to any masked training question was 0.162. Shared sentence patterns, definitions and the same schema remain.

One of 192 requests repeats a parameter combination when we ignore the names. The reverse per-person request of scenario 39 (index 38) has the same direction relative to mention order, mean voltage, PO8, limit 76 and minimum four as training rows 841–844 and 1,865–1,868 (one-based). Keep it in the primary analysis and report the all-twelve score without that entire scenario as a sensitivity check. Validation has no repeated plan.

Using the true name spans, independent bag-of-words classifiers correctly identified all four of metric, summary, report and direction on 41/192 questions. A nearest training question by masked trigram similarity gave the right direction on 128/192. Neither control executes queries. These checks measure how much can be inferred from vocabulary. They do not rule out memorization or template learning. [Audit code](../../../projects/eeg/lab/unified_overlap.py)

## Additional descriptive comparisons

After seeing the repeated recording checks and before grading the new panel we added [two untuned controls](../../../projects/eeg/lab/unified_controls.py). Both see the same final requests, use the same base weights, batch size and sampling settings and get the same output budget. The five-shot version receives the first training conversation of each report type in their original order, positions 0, 4, 12, 20 and 28. This gives an example of every output type in every request without choosing one for a particular question. It costs extra input tokens. The original six-way comparison and its primary endpoint stay fixed.

The [retention check](../../../projects/eeg/lab/unified_retention.py) uses exactly matched scenario and decoding seed. We ask how often the new fit solves a whole twelve-query block solved by at least one specialist and how often it solves a block all four missed. Their union is an oracle that gets to see outcomes, so it cannot be used for prediction.

## Wording follow-up after reviewing the primary scores

Each wording pair appeared in only three scenarios, spanning three channels and three group statistics. Errors on a wording might reflect those assignments. To examine this, take scenarios 1–16 in order, keep everything except the subtraction clause and cross each scenario with all 16 pairs of phrases. This gives 256 twelve-query blocks. Run [the diagnostic](../../../projects/eeg/lab/unified_cross.py) once on the unmodified primary fit with sampling seed 1042. Each phrase occupies six batches of 32. Sampling draws advance across batches. The diagonal repeats the original questions and some individual clauses recur. Treat these results as a descriptive check within the same dataset. No retraining, model choice, primary score or interval depends on it.

## What one adapter retained

A research assistant might request “subtract Farune from Melbor kite” while a database lists Farune first. At issue is whether the sign follows the question when the database changes order. The program must filter trials, enforce a minimum separately for both conditions, form within-person differences and report the requested result. The assistant receives the method and a schema. It writes SQL that the evaluator runs separately.

On the new panel the primary fit passed **111/144 blocks (77.1%)** against **80/144 (55.6%)** for balanced. The paired difference was **+21.5 percentage points** with a 95% percentile interval of **+3.5 to +41.7** across 16 wording clusters. It led on seven wording pairs, tied on eight and lost on one. The replication passed 105/144 blocks (72.9%). Two training runs leave substantial uncertainty about variability across fits.

| Training | All 12 /144 | Listed 8 /144 | Unlisted 4 /144 | Per person 6 /144 | Group 6 /144 | All 12 by seed /48 | Exclude #39 /141 | Correct /1,728 | Reversed /1,728 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| No lists | 25 | 35 | 41 | 27 | 41 | 8, 8, 9 | 22 | 1,021 | 210 |
| Balanced | 80 | 93 | 80 | 90 | 83 | 27, 27, 26 | 77 | 1,407 | 236 |
| Language | 58 | 68 | 67 | 79 | 62 | 19, 18, 21 | 56 | 1,145 | 110 |
| Mixed | 74 | 85 | 76 | 78 | 88 | 25, 25, 24 | 74 | 1,289 | 105 |
| Unified 42 | 111 | 123 | 111 | 119 | 111 | 37, 37, 37 | 108 | 1,580 | 112 |
| Unified 73 | 105 | 114 | 105 | 105 | 105 | 35, 35, 35 | 102 | 1,514 | 180 |

Across the 576 paired list swaps, unified 42 stayed correct in 540 and reversed in 36. Unified 73 stayed correct in 516 and reversed in 60. Neither changed grade on any swap. This is stable behavior even when the sign is wrong. Across unlisted requests unified 42 had 500 correct, 40 reversed and 36 other misses. Mixed had slightly fewer reversals overall than unified 42 and many more other misses (334). We cannot declare the sign problem solved.

A block counts only when the same model answers all twelve correctly at one decoding seed. The primary fit kept 75/80 balanced successes, 25/25 no-list successes, 52/58 language successes and 71/74 mixed successes. These sets overlap. Of the 99 distinct blocks solved by at least one earlier model, it kept 91. It also solved 20 of the 45 missed by every earlier model. The replication kept 91 and added 14. These comparisons are descriptive.

| Complete group blocks /36 | Variance | Standard error | Approximate interval | Positive fraction |
|---|---:|---:|---:|---:|
| No lists | 9 | 9 | 15 | 8 |
| Balanced | 21 | 24 | 23 | 15 |
| Language | 16 | 15 | 22 | 9 |
| Mixed | 26 | 18 | 26 | 18 |
| Unified 42 | 30 | 30 | 24 | 27 |
| Unified 73 | 30 | 30 | 24 | 21 |

These columns also differ in wording and calculation settings. Mixed leads on intervals here. We did not separately randomize the choices of statistic, signal type or channel, and the unified training set is three times the size of a single earlier fit. We cannot isolate the benefit of individual recipe changes or claim an advantage at equal training cost.

## Repeated development checks

These protocols informed training design. They show whether the new fit carried forward earlier skills. They cannot serve as fresh estimates. The comparator is the highest reported result among the four preceding adapters evaluated on each particular check. We did not run all four on every historical panel.

| Task | Earlier best | Unified 42 | Unified 73 |
|---|---:|---:|---:|
| Original, both list orders /64 | 64 mixed | 64 | 63 |
| Original, no list /64 | 61 language | 59 | 52 |
| Fixed mention order, eight variants /32 | 31 balanced | 32 | 32 |
| Initial per-person contrasts /96 | 84 balanced | 96 | 83 |
| Initial paired reports /384 | 333 balanced | 384 | 305 |
| Of these, withheld combinations /120 | 108 balanced | 120 | 93 |
| Direction wording /192 | 135 language | 186 | 154 |
| Background context /96 | 96 language | 95 | 93 |
| Joint, all eight /96 | 69 balanced | 90 | 86 |
| Imagined hand movements /120 | 120 no lists and mixed | 120 | 120 |
| Visual oddball /60 | 60 no lists and balanced | 60 | 60 |
| Auditory oddball /60 | 60 no lists, balanced and mixed | 60 | 60 |

The initial reports include variance, standard error, normal intervals and positive fractions. The 120 withheld blocks are 40 combinations at three sampling seeds. They test peak percent power change or intervals of peak contrasts. Both fits did well on the joint task but seed 73 lost ground on the initial checks. We cannot assume every retrain keeps the gains.

Both fits returned identical answer files for imagery and the two oddball paradigms, despite distinct weights. Each of the 240 blocks includes four queries. They reuse three groups of 24 participants, with as few as three complete pairs available at some thresholds. This tests implementation of specified formulas on tables derived from recordings. It supplies no evidence of classification accuracy, choice of estimator or reliability of scientific conclusions in small cohorts.

| General probe /36 | Untuned | Mixed | Unified 42 | Unified 73 |
|---|---:|---:|---:|---:|
| Follow instructions | 18 | 26 | 19 | 16 |
| Knowledge | 27 | 28 | 30 | 27 |
| Arithmetic | 4 | 7 | 4 | 11 |
| Tool arguments | 0 | 36 | 33 | 34 |

Each probe reuses twelve short items at three sampling seeds. For seed 42, tool arguments are substantially better than untuned, but mixed retained more of this skill and followed more instructions. Arithmetic is weak. These tiny checks cannot establish broad capability preservation.

Earlier protocols and numbers are in the [initial study](PAIRED.md), [recordings](PAIRED_TRANSFER.md), [direction test](PAIRED_SYNTAX.md), [context and general probes](PAIRED_CONTEXT.md) and [joint study](PAIRED_JOINT.md).

## Verification

Both fits reached update 768 with the same 3,072 training and 64 validation inputs. The training logs reported 720.0 and 726.8 seconds of trainer runtime respectively. Those figures exclude model startup, preflight, separate text generation and CPU scoring. The model and data hashes, split counts and trainer receipts were checked separately. Regrading all 21,536 stored responses in the six-arm study and repeated checks from the compressed archive reproduced the component reports exactly in the offline Halo image. This verifies stored inference. It does not measure whether a fresh GPU run produces identical answers.

[Full scores](unified-summary.json) · [Overlap of successes](unified-retention.json) · [Archive fingerprints](unified.sha256) · [Reproduction instructions](UNIFIED_REPLAY.md)

## What training bought us

The [additional controls](unified-controls.json) passed zero complete blocks. Untuned Ministral had 0/1,728 correct individual answers, one opposite, 37 truncated and 1,690 other misses. Five worked examples lifted it to 63/1,728 correct with 29 opposite, two truncated and 1,634 other misses. The executable grader accepts equivalent queries, and all 63 five-shot successes differed from the exact answer text. These numbers characterize this prompt, model and execution environment. They do not bound the performance of a better prompt, another model or a hand-built parser.

The [literal comparison](unified-errors.json) makes the learned behavior unusually easy to inspect. All 1,580 correct primary answers matched the generated reference SQL byte for byte. The model learned to map a request to a known program pattern with the correct labels, parameters and arithmetic. There is no evidence here that it designed novel analyses.

All 112 primary reversals used first-mentioned minus second-mentioned when the intended direction was the reverse. They came from three phrase pairs asking which difference should be positive. Reordering the inventory did not fix that interpretation. The other 36 misses came from the no-list version of one wording family. The model included the noun “estimate” in the label. Removing that suffix in a text comparison accounts for all 36, but we gave no credit for repaired queries. Seed 73 had 180 backward reversals and 34 suffix errors.

Seed 42 solved the same 37 of 48 scenarios at all three decoding seeds. Seed 73 solved the same 35 of 48. The gains also differ by signal. Of 36 blocks per signal and summary, seed 42 versus balanced passed 27 vs 14 for mean voltage, 30 vs 15 for peak voltage, 27 vs 21 for mean power change and **27 vs 30 for peak power change**. These exploratory slices temper the overall gain. Peak power change is absent from the training targets.

The strongest practical use is drafting a familiar analysis for inspection. Write the signed difference explicitly and verify that the generated condition strings match the database. Reversing the label list alone cannot detect an answer that is consistently wrong.

## Provenance

The first 13 single-GPU jobs used the public Halo image on Hugging Face Jobs. Source revisions were 8a25983b for both fits and their recording and general checks, ed191eec for earlier models on the new panel, 3724dc68 for unified generation on the new and earlier panels, e30ee023 for the two untuned controls and c029050d for the wording diagnostic. The primary comparison, both optional controls and the later wording diagnostic have separate records. This candidate uses its own checkpoint and evaluation command. The previous adapter and its test form a separate study.

## Additional hosted comparison fixed after local evaluation

To see how much a hosted model can do with the same instructions alone, take one full scenario from each wording group, always the first in file order. These are scenarios 1–16, including all four group reports and each signal and summary combination four times. Run all twelve variants once on Claude Sonnet 4.6 and GPT-5.4 with no examples. Compare with seed 1042 on those exact messages from the original local runs. Require the same execution results and count truncated answers as failures. Use OpenRouter with data collection denied and zero retention requested. Only synthetic prompts are sent. Hosted sampling differs from local decoding. This secondary comparison cannot support a model ranking.

### How easy was it to close the gap?

On these 16 scenarios, [the hosted pass](unified-hosted.json) exposed a problem with the way we asked for group reports. The prompt first specifies two per-person columns and then overrides that instruction for groups. For example, GPT-5.4 returned the fraction alone for `3-positive-0-0`. Claude returned only the standard error for `4-se-0-1`. Both omit the sample size and mean.

After reading these failures, we [fixed a reminder](../../../projects/eeg/lab/unified_clarity.py) for all 96 cohort prompts. We left all per-person answers alone and reran the 96 changed prompts for each model. The same offline tests and denominators apply. The group comparison uses one draw per prompt, with new batching for the local models. This is exploratory and the intervention favors the observed failure mode.

| Model | Per person /96 | Group /96 | Group with reminder /96 | Complete /16 | Complete with reminder /16 |
|---|---:|---:|---:|---:|---:|
| Untuned | 0 | 0 | 0 | 0 | 0 |
| Unified 42 | 91 | 87 | 87 | 12 | 12 |
| Claude Sonnet 4.6 | 87 | 54 | 79 | 1 | 5 |
| GPT-5.4 | 90 | 41 | 84 | 2 | 10 |

[The comparison](unified-clarity.json) shows why the original gap overstates the case for training. GPT closed eight of ten blocks with a short clarification. The local adapter's advantage here is giving a consistent output on a narrow task. We did not compare optimal prompts, inference costs, reasoning budgets or latency. Claude used temperature 0.2 and GPT used reasoning effort none. Both had 768 output tokens. OpenRouter usage across both stages was $3.628893 for 576 synthetic requests. We used no hosted output for training.

### Changing the words while keeping the calculation fixed

After seeing sign errors we [crossed](unified-cross.json) all 16 wording pairs with the same first 16 scenarios using training seed 42 and decoding seed 1042. Every cell had the original twelve variants. Twelve pairs passed all 16 scenarios. The phrases using “lower than” and “smaller than” passed 1 and 5, while “falls below” and the possessive “estimate” pair passed none. The total was 198/256 blocks. The three comparison phrases produced 58, 41 and 96 backward sign errors respectively. The possessive pair produced 64 misses. In this stress test, swapping the list changed the grade on three comparisons. The perfect list stability in the primary panel has a boundary.

## Paired rerun and reassigned labels

[The same-job run](unified-matched.json) used a single H200 for the unmodified base followed by the preselected adapter on the same inputs. The same-job comparison reproduced all 144 block outcomes for both models. Both response files were byte-identical to the original separate runs. The full in-image run reproduced both response files and the offline scoring report on one H200. It took 23 min 53 s including base model download, inference and grading, with a mounted copy of the adapter. The 24-minute estimate excludes provisioning and fetching the adapter.

[Label test](unified-remix.json) with seed 20261213. We reassigned the same subtraction phrases and replaced the 96 condition names with numbered cues. The unified model passed 108/144 blocks (1,602/1,728 queries) and untuned passed 0/144 (1/1,728). Of 576 list swaps, nine turned correct answers into reversals and three produced other misses. The calculations and table values stayed fixed. The unified fit made 102 opposite-sign errors, 24 other misses and 0 truncated responses. The original three decoding seeds still repeat the same 48 scenarios. This post-result sensitivity test did not change the checkpoint or primary comparison.

The five further single-H200 jobs covered two paired runs (original and relabeled), the reporting reminder, a native in-image comparison and an independent check of the in-image grader. The paired runs used generation from 0a8cece5 and offline grading from df843aff. The reminder used the same generation snapshot with the hosted and reminder modules from b64bda93 and 07df8ab6 and the native runs used c042ba57. The hosted inputs were fixed at b64bda93 and 07df8ab6.
