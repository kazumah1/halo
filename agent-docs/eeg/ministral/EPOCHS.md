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
