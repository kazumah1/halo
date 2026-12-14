# Did the query models see these requests during training?

Across both adapters’ training and validation sets and the worked example, **no question, complete reference query or full protocol matched any of the 96 new named requests or the 120 reused requests**. Both adapters learned from the same SQL template. The [follow-up](VARIED.md) tests filling that template under changes of language and vocabulary.

The [audit](varied-audit.json) compares the [first study](program-lock.json) with the [follow-up](varied-lock.json). It reads no model outputs. We treat the [named requests](PROGRAM_BLIND.md) as the primary panel. The 120 [recorded requests](PROGRAM_EXTERNAL.md) match the first study exactly, including their measurements. Their earlier failures informed the new training design. They provide a diagnostic of the attempted fix.

## Which parts of the answer were familiar?

The table counts **distinct requested values** in the 96 named requests. An ordered contrast is a pair of condition names in subtraction order. Channel sets ignore order. Numerically equal margins count once.

| Requested value | Distinct in named panel | Also used in original training | Also used in varied training |
|---|---:|---:|---:|
| Ordered contrast | 24 | 0 | 0 |
| Channel set | 40 | 4 | 4 |
| Feature label | 12 | 0 | 0 |
| Minimum count | 5 | 5 | 5 |
| Margin | 5 | 3 | 4 |

Eleven requests use a channel set present in each training split. The original model saw the requested margin in 52 requests and the varied model in 74. These counts compare values that the training SQL actually uses. They exclude names that appear only as distractors. A new label can still resemble familiar words or time windows. The audit cannot determine what the pretrained model saw.

## Repetition within and across training sets

The varied training set contains 605 examples from the new generator and 419 from the original generator. Its 1,024 questions and 1,024 SQL strings are distinct. There are 1,023 protocols. Items `varied-459` and `varied-743` differ in the order of T7, FT9 and T8 but ask for the same calculation. No protocol recurs in its 64 validation requests. The [original audit](PROGRAM_AUDIT.md) found 1,023 distinct training SQL strings, 1,022 protocols and one query shared with validation.

The two training sets share three protocols, one with identical SQL. A fourth protocol occurs in the original validation set and the varied training set. The two models share the table definition, decision rules and query structure. Removing quoted values and numbers from the target SQL leaves only the variants for one, two or three channels.

## How similar was the wording?

We used the [same overlap definitions](PROGRAM_AUDIT.md) on analyst questions alone. The system rules, worked example and appended list of labels were excluded. The numbers are maximum Jaccard similarities between individual questions from the two sets. We also checked exact, normalized and digit-masked wording.

| Compared with the named panel | Token triples | Five-character spans after masking |
|---|---:|---:|
| Original training | 0.016667 | 0.105769 |
| Original validation | 0 | 0.092308 |
| Varied training | 0.027778 | 0.136273 |
| Varied validation | 0.021739 | 0.111776 |
| Worked example | 0 | 0.058524 |
| First synthetic test | 0.044118 | 0.154135 |

Neither training set, validation set nor the worked example reached 0.80 against any follow-up request on either measure. No normalized or masked question matched across those boundaries. Within the named panel, 27 question pairs match after masking digits. The six writing patterns recur, and neighboring requests differ by a single instruction. Treat the 48 paired edits as the sampling units. Between varied training and validation, 42 comparisons reach 0.80 on the masked character measure. These are descriptive checks for textual reuse. They cannot rule out paraphrases or the influence of a known task design.

## Can the label list give away the edit?

The inventory contains every condition, channel and feature label in sorted order, including distractors. It is identical for both requests in **108/108 pairs**. The audit checks every plain prompt and every prompt with the inventory, with and without the worked example. It verifies the stored label sets directly against each recorded table. The 48 named pairs use 12 distinct inventories. The recorded panels use one each. The list can identify a study and show the spelling of valid labels. It cannot distinguish which member of the pair the analyst requested.

The controls below use the true parameters to render the trusted query, then repeat with its partner’s parameters. Each query must return the complete correct report on both generated tables and, where applicable, the measured cohort.

| Panel | Correct parameters | Partner’s parameters |
|---|---:|---:|
| Named | 96/96 | 0/96 |
| Visual | 48/48 | 0/48 |
| Auditory | 48/48 | 0/48 |
| Motor | 24/24 | 0/24 |

On each recorded panel the wrong parameters also fail on the measured tables alone. The grader distinguishes the intended edits on these inputs. The renderer and evaluator use the same protocol metadata, so this cannot independently establish the meaning of the prose.

## Reproduce

From the checkout root use Python 3.12 with NumPy and Requests. Set `FIXED` to the directory with the three frozen recorded panels and `OUTPUT` to a new filename. The [audit script](../../../projects/eeg/lab/varied_audit.py) uses the trusted reference template exclusively.

```bash
python -m projects.eeg.lab.varied_audit "$FIXED" "$OUTPUT"
cmp "$OUTPUT" agent-docs/eeg/transfer-study/varied-audit.json
```
