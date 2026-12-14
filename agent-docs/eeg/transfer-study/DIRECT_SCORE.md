# Score the frozen direct study

Use the [protocol](DIRECT.md), the full directory of eight input panels and one or more complete archives written by [the inference runner](../../../projects/eeg/lab/run.py). Each model must occur exactly once across the archives. One archive can cover multiple models. A single model suffices to check the data and get counts. Comparisons appear only for available model pairs.

```bash
python -m projects.eeg.lab.report --root "$FIXED" --output report.json base.jsonl direct.jsonl
```

The [offline scorer](../../../projects/eeg/lab/report.py) checks the [manifest](direct-panels.json), panel digests, run settings, model aliases and all three seeds. It regenerates each request and checks the identity, request digest and position of its answer. Missing, extra, repeated or reordered records invalidate the archive. Each arm has 2,304 responses. The output must be a new file. Compare the raw archive hashes in the report to those recorded at collection. Request digests alone cannot authenticate returned text or establish which weights a server loaded.

## Read the primary result

In `panels.unseen.table`, look at `arms.direct` and `arms.base`. Divide `complete` by `pairs` for both requests correct in the same seed. There are 216 pair trials across 72 tables and 432 individual responses. Use `comparisons.direct_minus_base.complete` for the paired estimate. A `delta` of 0.05 means five percentage points. The `ci95` endpoints use the same units.

For each contrast, average the three matched seed differences within each table. Draw 10,000 bootstrap samples of whole tables with replacement within family, preserving family sizes. For [planning controls](PLAN_CONTROL.md), group by reversal, changed minimum or equivalent plan instead. Use NumPy's default generator with seed 0 and the 2.5th and 97.5th percentiles. Counts of tables gained and lost use the signs of their seed-averaged differences. Secondary intervals have no multiplicity adjustment. Keep panels and variants separate, especially the two motor references on the same trials.

## Read the counts

Each arm reports totals, `by_seed`, and `strata` for each family or control group. All denominators include malformed responses. Use the reference to determine eligibility.

| Numerator | Denominator | Interpretation |
| --- | --- | --- |
| `solve` | `requests` | Entire response correct |
| `plan` | `requests` | All plan fields correct under the grader's schema check |
| `both_plans` | `pairs` | Both plans correct in the same seed |
| `decision` | `requests` | Correct category, including insufficient |
| `qc_failing` | `failing` | Exact set of failing rows when at least one required row fails |
| `difference_eligible` | `eligible` | Exact signed difference when every required row qualifies |
| `solve_failing`, `solve_eligible` | `failing`, `eligible` respectively | Exact answers by quality status |
| `missed_failures` | `failing` | Reported a number despite inadequate evidence |
| `refusals_eligible` | `eligible` | Declared insufficient despite adequate evidence |

For the [training control](ABLATION.md), the last two error counts require a schema-valid output. The report separately counts `invalid_failing` and `invalid_eligible`. The `inconsistent` count flags schema-valid contradictions between a null difference and the insufficient decision. These can overlap other error counts. The `schema_errors` total includes `parse_errors`, which count responses that did not yield one JSON object with unique keys. The `finish` histogram reports server stop reasons. No answer gets repaired or retried for grading.

For the two plan-only panels, a solve is exactly a valid correct plan. The additional field counts follow the [planning grader](PLAN_CONTROL.md). Arithmetic and quality counts do not apply.
