# A common test for all four new fits

## Plan before inference

Each follow-up has its own test. To see whether a model can handle the challenges together, run the untuned model, the earlier trial adapter and all four new adapters on identical fresh questions. This test has no effect on training, the original submission, or its evaluation.

An independent AI writer received the parameter schedule and task requirements without seeing training examples, code or outputs. Each of [32 scenarios](../../../projects/eeg/lab/paired_joint_voice.json) has a study description, filtering rules, two subtraction directions with names mentioned in the same order, and one group question. Use both list orders, both directions, and both a per-person and a group report at three decoding seeds. The shared instructions supply formulas. The statistical endpoints are sample variance, standard error, an approximate normal interval and fraction strictly positive. Eight scenarios per endpoint cross mean or peak with voltage or percentage power. Some settings vary together, so test the full task and avoid attributing errors to individual parameters.

The primary outcome requires all eight programs correct at one decoding seed on four synthetic tables including an empty set of complete pairs and a singleton. A correct program must execute to the independently computed answer. The primary comparison is mixed training against balanced training. Report all models, per-person and group results, each seed, and sign errors. Bootstrap by scenario carrying all eight prompts and all three seeds together. Additional comparisons are descriptive. One fit per recipe cannot establish training stability.

[Input fingerprints](../../../projects/eeg/lab/paired_joint_lock.json) · [Scoring](../../../projects/eeg/lab/paired_joint.py)

## Observations

| Model | Person /96 | Group /96 | All eight /96 | Per seed /32 | Correct /768 | Reversed /768 |
|---|---:|---:|---:|---|---:|---:|
| Untuned | 0 | 0 | 0 | 0, 0, 0 | 0 | 0 |
| Earlier trial | 0 | 0 | 0 | 0, 0, 0 | 203 | 148 |
| No lists | 3 | 20 | 3 | 1, 1, 1 | 239 | 60 |
| Balanced | 73 | 70 | 69 | 23, 23, 23 | 674 | 66 |
| Language | 43 | 38 | 32 | 10, 12, 10 | 410 | 15 |
| Mixed | 59 | 72 | 52 | 17, 18, 17 | 625 | 33 |

The balanced fit passed the same 23 of 32 scenarios at each seed. The mixed fit lost 17.7 percentage points against balanced on complete blocks (95% paired scenario bootstrap interval −37.5 to +3.1). Mixed improved on three scenarios and lost on nine, with twenty ties. Its group score was slightly higher, and it made fewer sign errors overall. The result does not settle which training recipe is better across new studies.

| Group blocks /24 | Sample variance | Standard error | Normal interval | Fraction positive |
|---|---:|---:|---:|---:|
| Untuned | 0 | 0 | 0 | 0 |
| Earlier trial | 0 | 0 | 0 | 0 |
| No lists | 6 | 2 | 6 | 6 |
| Balanced | 18 | 15 | 16 | 21 |
| Language | 12 | 9 | 4 | 13 |
| Mixed | 18 | 18 | 18 | 18 |

### Why a zero flip count is insufficient

In 384 comparisons we move the list from the requested subtraction order to its opposite. A correct answer became the reversed calculation 141 times for the earlier trial adapter, 42 times with no-list training, zero times for balanced and language, and three times for mixed. Untuned had no correct answers to lose. Even for balanced, six answers changed from correct to other failures, six from reversed to correct and six from other failures to correct. Thirty pairs remained reversed in both orders. In all, 66 of its 768 answers executed the opposite calculation. The list still matters for some prompts.

For example, the balanced fit passed all eight versions of scenario 07 at every seed but missed at least one version of scenario 13 at every seed. Those prompts assign signed weights to the two conditions in different ways. These observations cannot identify a single cause. The same balanced fit struggled on the [original motor recording check](PAIRED_CONTEXT.md), while the mixed fit passed all 120 motor blocks and missed 46 of 60 visual blocks. Keep the original submission separate from these exploratory fits.

[All results, including failures](paired-joint-summary.json) · [Inspect the questions](space/paired.html#joint) · [Reproduction](PAIRED_REPLAY.md)
