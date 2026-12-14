# Can the model ignore label order and compute paired statistics?

## Protocol before generation

This experiment uses new synthetic inputs after finding a sign error on the earlier trial study. No checkpoint from this experiment replaces the original submission. Two separate AI writers supplied [32 directions and their reversals](../../../projects/eeg/lab/paired_voice.json) and [32 cohort requests](../../../projects/eeg/lab/paired_reports.json) without access to scores, model outputs or training examples. The investigator supplied the schema, statistical definitions and task distribution. The same 32 underlying scenarios recur across analyses and seeds. They are the unit for uncertainty.

Compare the earlier trial adapter with two new Halo SFT fits from the pinned untuned Ministral 3B. Both use seed 42, 256 updates and the same 1,024 targets in the same order. Each training block pairs both subtraction directions with both orders of an irrelevant list of condition names. The **balanced** fit sees those lists on seven out of eight rows, with some lists omitted to preserve the plain interface. The **bare** control sees no lists and hence has duplicate inputs. Both learn per-person answers and complete-pair statistics. Both withhold peak percentage change in every report and all peak confidence intervals in training and validation. This isolates exposure to the lists within the new recipe, subject to training variability. Comparison with the earlier adapter also changes the training mix.

Generate once at each of seeds 1042, 1043 and 1044, with the earlier decoding settings. Include the untuned model as a one-seed floor. For each scenario evaluate the question and its reverse without a list and with both orders. For cohort reports cross both directions and both orders with sample variance, standard error, normal interval and positive fraction. The list contains both names without any signal values. Each query must execute correctly on four hidden synthetic tables, including zero and one complete pair. A separate Python implementation computes expected results. A failed or truncated response counts as a miss.

- Primary order endpoint is the proportion of per-person blocks passing both directions and both lists. Also report reversed subtraction, performance without a list and the cost of an opposing list.
- Primary cohort endpoint is the proportion of reports passing all four direction and list variations. Report all statistics separately and split results by unseen combinations. No best-seed selection.
- Use paired resampling of 32 scenarios, carrying all variants and seeds together. This measures uncertainty over these scenarios, excluding variation from retraining.
- After a failed reference self-check on a tied peak, we switched all synthetic signal units to eighths before model inference. This avoids a tiny binary subtraction error changing the sign of zero. Keep exact ties. [Locked digests](../../../projects/eeg/lab/paired_lock.json).

This checks SQL generation for specified calculations. It cannot establish clinical validity, valid small-sample coverage, recognition of an appropriate statistical test or interpretation of raw recordings. The interval is the specified normal approximation.

## Could the questions have leaked?

After removing the instructions and inventory, the 1,024 training rows have 512 distinct analyst questions. Validation has 32. Across 320 test requests before adding inventories (32 scenarios × 2 directions × 5 outputs), no question or complete parameter specification repeats one in either split. Replace the two names by their order of mention. The largest Jaccard similarity between the sets of consecutive three-word sequences of a test question and a training question is 0.097. The mean nearest match is 0.039. All splits share the schema, mathematical definitions and SQL templates. This audit cannot exclude pretraining exposure or generalization by filling template slots.

As a diagnostic, give a simple word-count classifier the spans of both condition names and hide their identities. Four independent naive Bayes classifiers trained on the training questions get all four choices right on 116/320 test questions. Individually they get direction right on 236, metric on 254, mean versus peak on 236 and output type on 254. This easier classification task skips channel and threshold extraction and never generates SQL. These are post-design checks. [Results](paired-overlap.json) · [Recompute](../../../projects/eeg/lab/paired_overlap.py).

## What changed

A switch means a program that was right with the requested condition listed first returned the opposite answer after swapping the list. There were **163 such switches in 192 comparisons** with the earlier adapter. The balanced fit had **zero**. The earlier model got every list-aligned question right. The balanced model traded away some of those easy wins, and also lost five correct requests on the plain interface. All comparisons below use the same 32 scenarios, including the 8 peak percentage-change scenarios.

| Model | Aligned | Opposed | No list | Correct → reversed | All four per person | All four per cohort report |
|---|---:|---:|---:|---:|---:|---:|
| Untuned, one seed | 0/64 | 0/64 | 0/64 | 0/64 | 0/32 | 0/128 |
| Earlier trial adapter | 192/192 | 29/192 | 173/192 | 163/192 | 9/96 | 0/384 |
| No-list training | 144/192 | 138/192 | 141/192 | 6/192 | 66/96 | 285/384 |
| Balanced training | 168/192 | 168/192 | 168/192 | 0/192 | 84/96 | 333/384 |

| Complete group reports | Variance | Standard error | Normal interval | Fraction positive | Withheld combinations |
|---|---:|---:|---:|---:|---:|
| Earlier trial adapter | 0/96 | 0/96 | 0/96 | 0/96 | 0/120 |
| No-list training | 72/96 | 70/96 | 70/96 | 73/96 | 67/120 |
| Balanced training | 84/96 | 84/96 | 84/96 | 81/96 | 108/120 |

The earlier model had no cohort training. The more informative comparison is between the two new fits. Balanced training gained 18.8 percentage points on the per-person test (paired scenario bootstrap 95% interval +3.1 to +34.4). It gained 12.5 points on complete group reports (−0.5 to +26.3). That second interval includes no difference. Seeds repeat the same questions and do not give us 96 independent scenarios. The largest arithmetic transfer result, 108/120, includes held-out combinations of operations under a familiar schema and explicit formulas.

Three scenarios exposed a different failure. For example, the request to take the mean for Coral arc away from the mean for Bamboo chime calls for Bamboo chime minus Coral arc. Across all three scenarios, the balanced model returned the reversed result in all 198 variants, even when the list disappeared. Insensitivity to ordering alone cannot establish comprehension. We kept this result and ran a [new wording study](PAIRED_SYNTAX.md).

[Scores and intervals](paired-summary.json) · [Interactive replay](space/paired.html) · [Transfer tests](PAIRED_TRANSFER.md) · [Reproduction](PAIRED_REPLAY.md)
