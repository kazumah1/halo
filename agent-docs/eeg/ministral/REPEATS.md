# How stable is a training run?

The initial checkpoint answered 88/96 paired trials. We next trained again from the same base using the same recipe, seed, image and tokenized inputs. This first repeat answered 73/96. All 528 untuned responses matched the original text. Loss agreed at update one and already differed at update two. The source of the divergence is unresolved.

After seeing that drop, we committed to **two additional** full, identical training and evaluation runs. Use the same source archive and tokenization digest as the first repeat. No tuning, checkpoint substitution, retries for performance, or selection of the most favorable result. Report each completed run separately including individual questions, numerical correctness, general instruction probes and agreement of untuned controls. The data and decoding seeds repeat. These runs only measure the sensitivity of this one recipe on the same items. They provide no new independent test cases.

Each repeat uses the [same recipe](../../../examples/sft/ministral3/ministral-3b-eeg.yaml), a single H200 for fit and generation, and a separate offline Halo container for grading. Use the [retraining instructions](README.md) to repeat the fit and decode with the resulting weights.

## The gap persisted but the score moved

| Fit | Pairs / 96 | Requests / 192 | Differences / 192 | Instructions / 36 | Same SQL output as original / 192 |
|---|---:|---:|---:|---:|---:|
| Original | 88 | 178 | 192 | 12 | 192 |
| Repeat 1 | 73 | 154 | 186 | 13 | 125 |
| Repeat 2 | 90 | 183 | 189 | 15 | 159 |
| Repeat 3 | 94 | 189 | 192 | 15 | 175 |

“Differences” counts queries with the correct numerical contrast for every subject across both test tables. The last column compares the complete generated text for each SQL request to the initial generation at the same seed. The 528 untuned responses matched byte for byte in each repeat. Each fit beat the same frozen parser (19/32 distinct pairs, equivalent to 57/96 when repeated) on this panel. Every fit also trailed the untuned model on the 12 instruction-following prompts, which the base answered correctly 18 times in 36 trials.

The original weights remain the ones to evaluate. A recipe rerun can produce a materially different model. In particular, perfect numerical correctness on the original fit did not persist in two of the three repeats. The three trainers recorded 240.4, 248.9 and 216.3 seconds respectively. These durations exclude setup and generation.

[Initial report](../transfer-study/results/confirm.json) · [Repeat 1](retrained.json) · [Repeat 2](repeat2.json) · [Repeat 3](repeat3.json) · [Regrade](SENSITIVITY.md)
