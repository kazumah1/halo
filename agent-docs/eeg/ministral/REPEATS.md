# How stable is a training run?

The initial checkpoint answered 88/96 paired trials. We next trained again from the same base using the same recipe, seed, image and tokenized inputs. This first repeat answered 73/96. All 528 untuned responses matched the original text. Loss agreed at update one and already differed at update two. The source of the divergence is unresolved.

After seeing that drop, we committed to **two additional** full, identical training and evaluation runs. Use the same source archive and tokenization digest as the first repeat. No tuning, checkpoint substitution, retries for performance, or selection of the most favorable result. Report each completed run separately including individual questions, numerical correctness, general instruction probes and agreement of untuned controls. The data and decoding seeds repeat. These runs only measure the sensitivity of this one recipe on the same items. They provide no new independent test cases.

Each repeat uses the [same recipe](../../../examples/sft/ministral3/ministral-3b-eeg.yaml), a single H200 for fit and generation, and a separate offline Halo container for grading. Use the [retraining instructions](README.md) to repeat the fit and decode with the resulting weights.
