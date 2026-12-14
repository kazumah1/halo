# Can the model write an analysis that runs on new people?

We introduced this study after seeing arithmetic failures on the [direct task](DIRECT.md). It is a separate training run and a new test. The development team knew the task format and the earlier results. A separate author wrote [the paired requests](PROGRAM_HOLDOUT.md) before the training generator existed. The training author could see that design. This is a test of transfer across wording, codebooks and measurements within one analysis family. It is not a blinded test of general EEG expertise.

## Frozen comparison

Start again from Qwen3-4B-Instruct-2507. Use the direct Halo recipe, seed 42, one epoch of 1,024 synthetic demonstrations, 64 development rows and the final step 256. No checkpoint selection. A single SQL pattern generates the answers. Every training and validation query must execute correctly and all assistant labels must survive the Halo collator. Neither the training process nor the model receives any participant measurements.

Ask each of base and trained for a single SQLite query, both without examples and with the same one worked example. The four arms are base, program, base_demo and program_demo. All see the same schema, quality policy and output contract. Only the user request specifies each contrast. No database inspection, parser feedback, candidates, code repair, retries for model errors or reference parameters. Use seeds 1042, 1043 and 1044, temperature 0.2, top-p 1 and up to 768 completion tokens. Run the same zero-example synthetic requests on the [two hosted controls](FRONTIER.md) for three unseeded repetitions within budget. No external data goes to these services.

The primary outcome is the fraction of 48 pairs where both queries produce the exact report for every person on two unseen databases per query. Accept one raw query or one entire SQL code block. Also show raw-only. Keep the three seed results together per pair for uncertainty. Compare program to both base and base_demo. A simple template with the correct slots supplied is the positive control. Anyone already holding these slots can use that template directly. The learned task is reading a request and binding the right slots, not discovering a new statistical method.

The [secondary test](PROGRAM_EXTERNAL.md) reuses earlier data after seeing the earlier direct scores. Require the same query to pass on the actual cohort and on counterfactual tables. Report each component. The synthetic grader generates subjects probing equality, failure on either condition, distractors, thresholds, missing values and sign reversals. It checks numerical answers by separate decimal arithmetic. It cannot prove equivalence on arbitrary databases. Repeated measurements on the same people are dependent.

Use the read-only SQLite grader only inside a disposable offline container with resource limits. The answer archive is inert text. Never paste generated queries into a live database.
