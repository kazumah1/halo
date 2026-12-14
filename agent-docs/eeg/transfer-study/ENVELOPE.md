# Does answer formatting change the comparison?

We added this post hoc check after seeing formatting failures in the hosted answers. Keep the [strict direct results](DIRECT_SCORE.md) and [hosted controls](FRONTIER.md) as the primary comparisons. The check asks how much the outcome changes when a consumer can read a Markdown block or skip introductory prose. It never asks a model to try again.

## Repeat the check

Use the [extracted kit](DIRECT_REPRODUCE.md) and set `HOSTED` to the directory of complete hosted passes in request order. Include every complete pass once, even when the model scored poorly. Run from the checkout root using Bash and a new output filename.

```bash
python -m projects.eeg.lab.envelope --root "$KIT/fixed" \
  --local "$KIT"/answers/{qwen,large,ablation}.jsonl \
  --hosted "$HOSTED"/*.ordered --output sensitivity.json
```

The [checker](../../../projects/eeg/lab/envelope.py) validates the fixed manifest, local records and provider request hashes. It requires all five local arms and one to three complete passes per hosted model. Check the recorded SHA-256 hashes against the released answers before interpreting scores. The command works offline and grades only the returned answer text. It neither uses hidden reasoning nor writes new responses.

## Three rules for every model

| Mode | Accepted response |
| --- | --- |
| `strict` | The original grader sees exactly the returned text. |
| `fence` | Also accept one complete JSON object inside a single triple-backtick block, untagged or tagged `json`. The opening and closing fences occupy separate lines. Only whitespace may surround the block. |
| `terminal` | Also accept prose followed by one final JSON object, bare or inside the same type of fence. |

In the last mode a nonempty prefix must contain a letter, have equal counts of opening and closing square brackets and contain no curly braces or other triple-backtick blocks. A bare object starts at the first opening brace. The parser rejects competing objects, trailing commentary, duplicate keys and incomplete blocks. It passes the original object text to the unchanged grader. It never selects among answers, fixes a field, rounds a number or fills in a missing value.

## Read the comparison

Only three panels share identical prompts across models. Use `panels.unseen` for plain synthetic tables, and `panels.synthetic` and `panels.blind` for planning. Under each mode, `arms` reports totals and `by_pass` counts. Local passes use matched seeds. Hosted passes follow the supplied file order within model and have no matched seed. Compare rates when pass counts differ.

- Divide `complete` and `both_plans` by `pairs`. Both requests must succeed within one pass. Divide `solve` and `plan` by `requests`. Check `direct_minus_base` for the corresponding differences in proportions across all three rules.
- `changed` counts unwrapped answers. `schema_errors` includes `parse_errors`. Among schema-valid answers, `wrong_plan` counts any plan mistake. The other `wrong_*` counts identify individual fields and can overlap. An invalid answer remains in the denominator.
- `truncated` counts a finish reason of `length`. `unknown_finish` counts null or empty finish reasons. Score all returns as received. For tables, `difference` includes correct nulls while `difference_eligible` counts correct arithmetic only where the request qualifies.
