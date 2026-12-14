# What transfers when the interface changes?

Reuse all 32 synthetic pairs from the post-SFT study. No new measurements or questions. Keep the full label inventory and vary the interface in two separate ways. In `renamed`, use the same per-person output with a different table name and six new column names. In `summary`, keep the original schema but ask for decision-group counts and mean signed differences. These inputs share analysis families, pairs and hidden tables with the post-SFT study. This is an exploratory interface test. Results cannot support selecting new weights or claims of fresh recordings.

Use the unmodified base and fixed step-256 adapter. One pass per model, seed 1042, temperature 0.2, top p 1, top k 0, batch 32 and cap 768 generated tokens. No demonstrations, resampling, query repair or answer selection. For comparison use only the same seed on the unchanged 32 pairs. The two prompts, reference targets and weight files are bound by the digests in `query_transfer._locked` and `transfer-lock.json`.

The primary endpoint in each mode is complete pairs out of 32. Report individual successes out of 64, execution, shape, truncations, full code blocks stripped and breakdown by edit. Require each answer to pass on both hidden databases with all expected rows, exact keys and no duplicates. Accept one complete SQL code block as in the primary grader. Keep invalid and truncated responses. Always execute SQL only in an offline, disposable, resource-limited container.

Grade each person from exact decimal values using the frozen count threshold, equal-site weights, signed difference rounded to four places and inclusive margin. In the summary task count each subject exactly once in their decision group. Require a numeric count equal to the true count and a numeric mean within 0.00005 of the exact mean of the four-place differences, allowing either unrounded or correctly rounded output. Require NULL for the insufficient mean. Do not emit empty groups. Order of result rows is arbitrary, but the three output columns must follow the instructions. Check known correct queries and queries for the other member of each pair before scoring.

## Post-hoc check with one example

The unchanged adapter passed 30/32 pairs with renamed columns but 0/32 for grouped output. After seeing that gap we added one example for **both** tasks and both models, keeping all other settings. The example uses the first training request with a correct answer for the changed interface. In the grouping example the demonstration supplies the structure of the additional aggregation. This measures the value of supplying a template on already inspected tasks. It cannot establish independent generalization. [Locked demonstration requests](example-lock.json).

## Outcomes

| Condition | Base pairs | SFT pairs | Base requests | SFT requests |
|---|---:|---:|---:|---:|
| Original interface, first pass | 0/32 | 31/32 | 0/64 | 62/64 |
| [Renamed](renamed.json) | 0/32 | 30/32 | 0/64 | 60/64 |
| [Grouped](summary.json) | 0/32 | 0/32 | 0/64 | 0/64 |
| [Renamed with one example](renamed-example.json) | 0/32 | 15/32 | 0/64 | 35/64 |
| [Grouped with one example](summary-example.json) | 0/32 | 0/32 | 1/64 | 0/64 |

All 64 trained queries executed with the renamed schema. None executed successfully across both tables for the grouped report. For example, the first grouped answer attempted to group by a decision that its inner query had never computed. Both sets of 64 reference answers passed. All 128 paired swaps failed.

A different field name and a different analysis are two distinct obstacles. The former cost one completed pair here. Grouping required a new aggregation and exposed a much larger weakness. A demonstration did not fix it, and it made renamed queries less reliable. Treat these results as a warning against silently extending the supported interface. [Regrade the two studies](SENSITIVITY.md).
