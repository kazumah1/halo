# Does preference training help with changing protocols?

Fixed before the additional runs. This is an exploratory sensitivity study after seeing the first confirmation and its instruction losses. The primary weights and all original grades remain unchanged. The first comparison is complete SQL pairs with DPO minus the published step-256 SFT. Other comparisons are descriptive. Include all outcomes.

Build 192 preferences from the first 192 **training** demonstrations, alternating four ways to make a plausible but wrong query. Reverse the contrast, replace one electrode, select a different measurement, or change the minimum usable count. Keep the original prompt and answer. No test prompts, observed failures or model outputs enter training. Run one pass of direct preference optimization with beta 0.1, four pairs per update, 48 AdamW steps at 0.000002, weight decay zero and gradient clipping at one. Compare summed assistant log probabilities including EOS with a cached SFT reference. Keep dropout off and change only the existing LoRA tensors. The starting model used Halo SFT. This additional optimizer is our own PyTorch implementation in the Halo image.

Compare base, unchanged SFT, SFT with half the LoRA contribution, and the last DPO step. Use the same three fixed decoding seeds, inventory, hidden-table tests, and no worked example or repair. Report the parser separately. In addition, grade 64 new general instructions on exact text after trimming. Group SQL uncertainty by pair within edit type, using 10,000 bootstrap draws. Preserve filtering, extraction, ordering and format results separately.

Two AI writers supplied 16 pairs each. One had prior aggregate context and an earlier example. The other had only the protocol and no access to earlier requests or results. Another agent wrote the 64 everyday instructions with aggregate context and no access to prior items. These are new synthetic tests, with no human validation. See the [overlap and swapped-answer audit](preference-audit.json) and the [frozen inputs](../transfer-study/preference-lock.json). The SQL skeleton still repeats and the new tasks use known operations.

## The additional optimization hurt

The original adapter completed exactly 31/32 pairs on each pass. Preference optimization cost 27 of 96 pair trials, a drop of 28.1 percentage points. The 95% bootstrap interval was −42.7 to −14.6 points. Averaging over seeds, 11 pairs got worse and none improved. The drop appeared for every kind of edit. This is one pass through one constructed set of negative examples. It cannot tell us whether preference training in general helps.

| Condition | Both requests / 96 | Requests / 192 | Everyday instructions / 192 |
|---|---:|---:|---:|
| Untuned | 0 | 0 | 113 |
| Original SFT | 93 | 186 | 99 |
| Half adapter contribution | 90 | 181 | 107 |
| SFT followed by DPO | 66 | 141 | 99 |

The fixed parser got 13/32 pairs on a single pass. The original adapter got 45/48 on the questions from the writer with prior context and 48/48 from the writer with no earlier materials. The DPO variant got 32/48 and 34/48 respectively. These 96 trials come from 32 pairs and three sampling seeds.

The everyday screen shows why we would switch this adapter on only for its intended task. On filtering, the original adapter got 9/48 compared with 25/48 for base. On ordering, it got 16/48 compared with 8/48. Half strength recovered some filtering accuracy at a cost elsewhere. Neither intervention establishes a general improvement. We retained the original checkpoint.

[All results including intervals and error counts](preference-results.json) · [Regrade the archives](SENSITIVITY.md)
