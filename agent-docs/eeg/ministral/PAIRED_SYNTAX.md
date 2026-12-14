# Does language training help with subtraction?

The balanced fit ignored list order on the per-person tests, but every variant in three scenarios inverted “take A away from B.” That panel now counts as development data for this follow-up. After seeing the error we rewrote only the contrast clause in 800 of the 1,024 training prompts, pairing different subtraction phrases while keeping the order of mention fixed within rewritten blocks. The assistant targets, their order, all other task parameters, validation set and training recipe stay fixed. We train once from the original base. [Training code](../../../projects/eeg/lab/paired_syntax_fit.py) was committed before importing the new questions.

A separate AI writer with the schema and task distribution but no access to this repository, training examples or results wrote [32 new question pairs](../../../projects/eeg/lab/paired_syntax_voice.json). All 64 labels are new. Each pair names the same two conditions in the same order but reverses the intended subtraction. Each scenario tests the person-level contrast and one group endpoint. Statistical follow-ups reuse earlier language. The fresh part is the direction wording and parameters. Compare both fits on both directions and both lists at seeds 1042–1044. Each block requires all four queries correct on four hidden tables including zero and one complete pair.

Count complete blocks out of 192 and estimate the paired change by resampling the 32 scenarios with both outputs and all seeds together. Separately report each output, direction errors, each seed, and performance of the language fit on the original panel at 1042. Run the same 48 short regression probes at all three seeds. These are diagnostics of one training run per recipe. No score from this revision changes a prior result. [Input fingerprints](../../../projects/eeg/lab/paired_syntax_lock.json).

### Wording sensitivity

During inference, a separate reader reviewed the questions without viewing any outputs. Keep all 32 scenarios for the primary comparison. Also report the subset excluding all nine flagged scenarios (zero-based indices 1, 4, 7, 8, 11, 14, 23, 29, 30). Seven imply that participants with too few trials might be omitted despite the shared rule to return NULL. Item 8 could imply selecting a peak before baseline correction. Item 30 refers to the first and last cues listed, which could refer to the appended inventory. This secondary subset has 23 scenarios and 138 blocks. Separately count all 66 variants of development scenarios 5, 19 and 24 at seed 1042. Those three motivated this change.

## Observed results

| Fresh direction questions | Balanced | Language |
|---|---:|---:|
| All four correct /192 | 57 | 135 |
| Per person /96 | 30 | 69 |
| Group /96 | 27 | 66 |
| Variance /24 | 3 | 15 |
| Standard error /24 | 6 | 15 |
| Normal interval /24 | 9 | 15 |
| Fraction positive /24 | 9 | 21 |
| Complete at seeds 1042, 1043, 1044 /64 each | 19, 19, 19 | 45, 45, 45 |
| After removing nine flagged prompts /138 | 30 | 90 |
| Reversed individual answers /768 | 240 | 84 |
| Other failures /768 | 11 | 3 |

Changing the contrast clause raised the complete rate by 40.6 percentage points (95% paired scenario bootstrap interval +23.4 to +57.8). The language fit improved on 15 scenarios, tied on 16 and lost on one. Even on the restricted subset, it missed 48 of 138 blocks. Sample variation over new training runs is unknown.

On the 66 development variants that motivated the change, the language fit got 52 right and missed 14. The balanced fit got all 66 backwards. Across the original panel at seed 1042 the per-person score rose from 28 to 31 out of 32 and the group score fell from 111 to 110 out of 128.

The language fit scored 9/36 on instruction following, 26/36 on knowledge, 3/36 on arithmetic and 0/36 on tool arguments. [All scores](paired-syntax-summary.json) · [Mixed training](PAIRED_CONTEXT.md) · [Shared test](PAIRED_JOINT.md)
