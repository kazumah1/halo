# Three-seed confirmation on new wording

We saw the [one-pass results](MINISTRAL_RESULTS.md) before specifying this follow-up. No more training or selection of adapters. Keep the exact step 256 weights. Two new AI agents with no prior questions, results or code independently authored 16 pairs each. One used memory and language requests. The other used feedback and response inhibition. The agents used the same underlying AI system and knew the protocol. All tables are synthetic.

The primary endpoint is the fraction of complete pair trials for tuned versus untuned Ministral 3B, with the same full label inventory. Require both correct queries on both hidden databases, including all output rows. Keep the untuned worked example and frozen parser as additional controls. No repair, filtering or voting. Use three sampling seeds, 1042 through 1044, with temperature 0.2, top-p 1, disabled top-k, a 768 token cap and batches of 32. Group uncertainty by pair within edit type, using the same paired bootstrap as before. Count the parser once per pair. Repetition of its score only aligns denominators.

The [general screen](../../../projects/eeg/lab/ministral_general.py) uses 12 fixed prompts each for following instructions, arithmetic, general knowledge and simulated tool arguments, with 128 generated tokens and the same seeds. Grade exact trimmed answers and strict JSON for tool arguments, reporting every category. These are screening questions written for this project. Good scores cannot rule out wider regressions.

[Request hashes](confirm-lock.json) · [Pre-inference audit](confirm-audit.json) · [Code](../../../projects/eeg/lab/ministral_confirm.py). The audit includes both training recipes and their validation data, plus prior named and writing panels. There is no complete question, query or protocol match. The SQL template remains shared. All reference queries pass and none survives the paired swap.

[Results including the instruction screen](CONFIRM_RESULTS.md)
