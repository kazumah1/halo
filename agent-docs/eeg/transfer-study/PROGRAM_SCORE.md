# Score the EEG query study

The [protocol](PROGRAM.md) asks whether one query correctly implements a request on participants the model never sees. Only run generated SQL in a disposable, resource-limited container with networking disabled. Supply the checkout and inputs as read-only mounts, with a separate writable output directory.

The [collection and scoring command](../../../projects/eeg/lab/program_run.py) takes the frozen measurement directory, an adapter alias of the form `eeg-sft-` followed by the SHA-256 of its checkpoint receipt, and the local response archive. Include the optional hosted archive only for the original seed. Use a new output path.

```bash
python -m projects.eeg.lab.program_run score "$FIXED" "$ALIAS" "$LOCAL" \
  --hosted "$HOSTED" --output /output/program.json
```

The command checks each response against the request order, arm, repetition, case ID and request hash. Verify the answer archive hashes separately. The [paired scorer](../../../projects/eeg/lab/program_score.py) requires every local arm to cover all 216 requests three times. The hosted control covers just the 96 synthetic requests per pass. A duplicate or incomplete pass invalidates the comparison. Missing answer text counts as a miss. For repeated identical SQL on the same case we reuse the grade, while keeping every repetition in the counts.

## Read the primary comparison

Use `fence.synthetic` for the specified outcome and `strict.synthetic` for raw answers. The first accepts raw SQL and also unwraps one Markdown code block occupying the entire response except surrounding whitespace. The block can be untagged or use SQL or SQLite in any letter case. Its opening and closing fences must be on separate lines. We never select between queries, remove prose or edit SQL.

For each arm, divide `complete` by `pairs`. Both requests in a [pair](PROGRAM_HOLDOUT.md) must solve within the same repetition. Each local arm has 144 pair trials across 48 pairs. Divide `solve` by `requests` for individual queries. The [grader](../../../projects/eeg/lab/program_grade.py) checks both hidden databases per request. All counts below require the metric to hold on both databases.

| Count | Requirement for one query |
| --- | --- |
| `executed` | The bounded SQLite runner executes the query. |
| `shape` | It returns three columns and exactly one row for every subject. |
| `qc` | Every insufficient result has a null difference and every eligible result has a finite number. |
| `difference` | Every difference matches the decimal reference, including required nulls. |
| `decision` | Every category matches. |
| `solve` | All differences and decisions match. |

See `by_edit` for direction, electrode, measure and count edits, and `by_repetition` for each pass. The totals also report removed fences, length stops and missing finish reasons under `unwrapped`, `truncated` and `unknown_finish`.

Under `comparisons`, read `program_minus_base.complete` and `program_minus_base_demo.complete`. The `delta` is a difference in proportions. Average the three matched differences within each pair. Draw 10,000 bootstrap samples with replacement, retaining 12 pairs per edit type, using NumPy's default generator with seed zero. The 2.5th and 97.5th percentiles give `ci95`. The signs of the within-pair averages determine `gained`, `lost` and `tied`. Edit-specific intervals and the individual-query comparison are descriptive. The intervals do not cover training-seed variation or correct for multiple comparisons.

## Check the secondary panels

Read `visual`, `auditory` and `motor` separately under each scoring mode. Each query must pass the [recorded cohort](PROGRAM_EXTERNAL.md) **and** the two hidden counterfactual cohorts. The same SQL runs on all three. Compare `real_solve` with `counterfactual_solve`, and `real_complete` with `counterfactual_complete`. The unprefixed counts require success on all three. These panels reuse people and measurements across requests, so we give counts without confidence intervals.
