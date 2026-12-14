# Can the model recombine trial operations?

This is a separate adapter and a separate experiment. We fixed its design after inspecting earlier EEG experiments. It cannot improve the primary score. The inputs are synthetic trial summaries, without patient data, raw waveforms or clinical targets.

The earlier SQL templates operated on one number per condition, site and feature. Here each person can contribute a different number of trials. Keep only trials at the selected channel with artifact score at or below a limit. Compute either a signed difference from baseline or a percent change on each surviving trial. Take the mean or largest signed value within each condition before subtracting conditions. A person with too few clean trials in either condition must still appear with a null result. The term peak refers to a maximum across trials in this exercise.

Train on **mean difference, maximum difference and mean percentage change**. Reserve **maximum percentage change** in both training and validation. This tests whether the model can combine familiar operations inside a known query structure. The schema and definitions stay in the prompt. We do not infer independent discovery of analysis methods.

## Locked design

- Run the standard [Ministral Halo SFT configuration](../../../examples/sft/ministral3/ministral-3b-eeg.yaml) on [1,024 demonstrations and 64 validation examples](../../../projects/eeg/lab/epoch_tasks.py) for 256 steps from the pinned base. No checkpoint selection.
- A separate AI writer received the protocol without access to the model, project files, scores or examples. It wrote [32 new pairs](../../../projects/eeg/lab/epoch_voice.json), with 16 requests per combination. These are synthetic, without human review. Requests in each pair share a wording pattern. One parameter changes.
- Compare untuned, untuned with one demonstration per trained combination and the separate adapter. One pass at seed 1042 per arm, temperature 0.2, top p 1, top k 0, batch 32 and a cap of 768 new tokens. No repair. Keep truncations as misses.
- Primary comparison is correct requests on the held-out operation combination against the three-example base. Also report the other combinations and complete pairs. A complete query must work for every person on two hidden tables, one generated for each side and both used on each side. Require exact keys and nulls with numeric error at most 0.00001. Allow one complete code fence. Grade only inside the offline container.
- The [audit](epoch-audit.json) checks all training and validation targets against a separate decimal calculation. All 64 correct queries passed. All 64 failed after swapping paired answers. [Frozen hashes](../transfer-study/epoch-lock.json) cover the full training data, requests and test tables. Shared SQL structure is intentional.

## Hosted context

As a separate follow-up, use Claude Sonnet 4.6 and GPT-5.4 on the same 64 synthetic questions with no demonstrations. Send no recordings, tables or answers. Use the [same provider settings](HOSTED.md) and maximum 768 output tokens. Keep the first completion from each provider, including failures to finish. Use the identical grading rule. This descriptive comparison uses different decoding settings. It cannot decide which model is better overall.

## Error analysis after the first pass

The new trial adapter got 57/64 individual requests correct. In six failures the generated SQL treated the word “peak” as part of a condition name. In another it used the wrong per-trial operation. For a post-hoc diagnostic, append the complete alphabetically sorted list of stored condition names to the final request for all three local arms. Keep the same prompts, tables, decoding, scoring and demonstrations otherwise. This is a measurement on the inspected questions, excluded from the primary result. The [input digest](../transfer-study/epoch-inventory.json) includes all messages.

## Outcomes before showing the labels

| Procedure | Base | Base + three examples | Trial adapter | Claude Sonnet 4.6 | GPT-5.4 |
|---|---:|---:|---:|---:|---:|
| Mean difference / 16 | 0 | 2 | 16 | 13 | 16 |
| Largest difference / 16 | 0 | 0 | 13 | 16 | 16 |
| Mean percent change / 16 | 0 | 0 | 16 | 16 | 16 |
| **Largest percent change / 16, held out** | **0** | **2** | **12** | **16** | **16** |
| Requests / 64 | 0 | 4 | 57 | 61 | 64 |
| Both requests / 32 | 0 | 1 | 28 | 30 | 32 |

Here “largest” means finding the largest signed change within each condition before taking the contrast. This differs from subtracting the two conditions first or finding the largest absolute value. Each request must handle missing channels, missing conditions and people with too few usable trials. Tests reuse 32 question pairs, with one generation per question per model. Both larger models outperformed this separate 3B adapter overall. The gain over the prompted local base supports training for this particular workflow.

For example, in pair 2 both trained queries looked up `Stop peak` and `Go peak` where the database stored `Stop` and `Go`. This would silently turn a supported contrast into a missing one. In pair 32 the adapter instead omitted division by the baseline and scaling by 100 in the second request. These are different errors and changing the list of condition names should only address the first kind.

[Local responses scored](epoch-results.json) · [Hosted responses scored](epoch-hosted.json) · [Offline replay](SENSITIVITY.md)

## Does the order of a label list change the sign?

The sorted inventory resolved all six suffix errors, but the adapter fell from 57 to 43 correct requests. Eighteen of the 21 failures exactly matched the SQL for reversing the requested subtraction. They occurred where ascending order put the second condition first.

To test whether this is an ordering effect, repeat the same inventory run with only the two names exchanged. Keep all three arms and 64 prompts. Compare exact matches to the reversed query, question-level switches between the correct and reversed queries, and accuracy split by whether the inventory order matches the requested subtraction. Count all other errors separately. This follow-up is exploratory and uses the same test cases. [Reverse-order inputs](../transfer-study/epoch-descending.json).

### Result of exchanging the names

The reference list alone could change the sign. Consider the same question twice, first with the list in the requested order of subtraction, then in the opposite order. On **42 of 64 questions**, the adapter went from the exact reference SQL to the exact SQL for the reverse subtraction. It stayed exact on 18 and matched neither string on four. Across both runs, all 42 exact reversals occurred when list order opposed the request. This string diagnostic is deliberately narrow. A different query can compute the same answer.

| Prompt | Untuned | Untuned with examples | Trial adapter | Complete adapter pairs |
|---|---:|---:|---:|---:|
| Original | 0/64 | 4/64 | 57/64 | 28/32 |
| Names ascending | 0/64 | 5/64 | 43/64 | 19/32 |
| Names descending | 0/64 | 12/64 | 37/64 | 17/32 |

The table uses execution on both hidden databases. Repeating the same items isolates sensitivity to irrelevant order. It gives no additional independent test cases. For a researcher this is a reason to verify the direction of the contrast before using a generated query, even if it runs successfully.

[Ascending](epoch-inventory.json) · [Descending](epoch-descending.json) · [Paired query comparison](epoch-order.json)

## Could a nearby training sentence explain this result?

We checked this after scoring. Strip the shared SQL rules, lowercase the question and split it into runs of ASCII letters and digits. Among 64 evaluation questions, none exactly matched a token sequence or a complete seven-field analysis plan in either the 1,024 training rows or the 64 validation rows. The largest word-set Jaccard similarity was 0.321 against training and 0.316 against validation. These checks address literal reuse. They cannot exclude semantic similarity or exposure during pretraining. The schema, definitions and much of the SQL structure are deliberately shared.

We also tried predicting **only the metric and aggregation**. This easier diagnostic ignores which condition comes first, the channel, artifact limit, minimum count and SQL generation. Neither control sees validation examples at fit time.

| Correct operation pairs | Three familiar combinations / 48 | Maximum percentage change / 16 |
|---|---:|---:|
| Copy the closest training question’s operations | 38 | 0 |
| Predict metric and aggregation separately | 47 | 0 |

The first method maximizes word-set Jaccard, breaking ties by generation order. It cannot produce the missing combination by design. The second uses two multinomial naive Bayes models with empirical class frequencies and add-one smoothing over the training vocabulary. It can predict unseen combinations. On the withheld questions it chose maximum difference eight times and mean percentage change eight times. Both shortcuts did well on familiar combinations, which makes the separate 12/16 execution result on the omitted combination more informative. A hand-written parser with the right vocabulary could still solve this task.

Run the following from the checkout root to recompute [the overlap and operation counts](epoch-overlap.json) without model calls or SQL execution.

```bash
python -m projects.eeg.lab.epoch_overlap > /tmp/epoch-overlap.json
cmp /tmp/epoch-overlap.json agent-docs/eeg/ministral/epoch-overlap.json
```
