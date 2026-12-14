# Checking the instruction-following loss

In the [three-seed screen](results/confirm.json) the base followed 18 of 36 instructions and the adapter 12. For example, given a request to convert “North Pier Map” to a lowercase slug with hyphens, the base returned `north-pier-map` three times. The adapter returned words with spaces. We retain that result regardless of the follow-up.

We asked another AI agent, without access to earlier inputs or answers, to write 48 new instructions. Each calls for an exact extraction, ordering, string transformation or filter. Twelve per category. Keep the same fixed system message, 128 token limit, sampling settings, matched seeds 1042–1044 and step 256 weights as the original [confirmation](CONFIRM.md). Score each answer after trimming surrounding whitespace, with all other characters significant. Report both totals, all categories and the number of prompts that gain or lose correct responses across the three seeds. Resample prompts within category 10,000 times for an exploratory 95% percentile interval. The new sample cannot replace the original one.

[Items](../../../projects/eeg/lab/fresh_instructions.json) · [Input digest](instructions-lock.json) · [Runner](../../../projects/eeg/lab/ministral_instructions.py)

[Results of both screens](CONFIRM_RESULTS.md)
