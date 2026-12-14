# Query overlap and grader controls

The [frozen study](PROGRAM.md) has 1,024 training examples, 64 validation examples, one worked example and 216 evaluation requests. The [audit](program-audit.json) found **one shared training and validation SQL answer**. No evaluation request matched a training, validation or worked example by question, normalized wording, masked wording, concrete protocol or full SQL. All splits share a schema, task rules and a single SQL template.

## What repeats

Training item `train-program-347` and validation item `train-program-1063` ask for the same protocol in different words and have identical SQL. Within training, items 43 and 329 share SQL. Items 286 and 372 also share a protocol with a different order of sites. The training generator supplies validation and the worked example. Treat validation as a check on this generator.

We compared the analyst requests alone. The shared system message and the repeated example in the demonstration arms would otherwise inflate the scores. Normalization lowercases ASCII text, retains letter sequences with optional numeric suffixes and decimal or integer tokens, and drops punctuation between tokens. Masking replaces every token containing a digit with `#`. It can merge distinct electrodes, thresholds and codes. A protocol comparison preserves the two condition labels in subtraction order, sorts sites and requires the same feature, minimum and numeric margin.

For each pair of requests, we divided the size of the intersection of two sets by the size of their union. The first set comparison uses consecutive triples of normalized tokens. The second uses consecutive five-character spans of the masked tokens joined by single spaces. We flag similarity of at least 0.80 on either test. This descriptive cutoff has no calibrated error rate. The table counts pairs, so one request can contribute many matches.

| Comparison | Largest token score | Largest character score | Character scores at least 0.80 |
| --- | ---: | ---: | ---: |
| Training and validation | 0.681818 | 0.968750 | 260 |
| Training and worked example | 0.270833 | 0.831633 | 3 |
| Training and any evaluation | 0 | 0.094086 | 0 |
| Validation and any evaluation | 0 | 0.091892 | 0 |
| Worked example and any evaluation | 0 | 0.061995 | 0 |

Within the 96 synthetic requests, 48 comparisons reach the token threshold. The paired design deliberately reuses most wording. The recorded panels also reuse wording across protocols. Lexical checks can miss paraphrases, prior exposure in pretraining, shared ideas and indirect influence from the evaluation design. The training author could inspect that design. Replacing quoted strings and numbers in the reference SQL leaves just three forms corresponding to one, two or three requested electrodes. A template can solve every request given the correct slots.

## Execution controls

The audit rendered the trusted SQL from each protocol and compared SQLite output against the [decimal grader](../../../projects/eeg/lab/program_grade.py). Both generated databases had to pass for each request. Each recorded request also had to pass on its frozen cohort. For the opposite control we kept the request and databases fixed and supplied the SQL for its paired partner.

| Split | Correct protocol solved | Opposite protocol solved |
| --- | ---: | ---: |
| Training | 1,024 / 1,024 | Unpaired |
| Validation | 64 / 64 | Unpaired |
| Worked example | 1 / 1 | Unpaired |
| Synthetic | 96 / 96 | 0 / 96 |
| Visual | 48 / 48 | 0 / 48 |
| Auditory | 48 / 48 | 0 / 48 |
| Motor | 24 / 24 | 0 / 24 |

All 120 recorded requests also rejected the opposite protocol on the measured cohort alone. These controls show sensitivity to the edited instructions on the tested databases. The grader and SQL renderer both use the same protocol fields, so the check cannot validate the interpretation of the prose, prove correctness on every database or rule out other incorrect queries that happen to pass.

## Reproduce

Use the [three frozen files](PROGRAM_EXTERNAL.md) and a new output path. The [audit script](../../../projects/eeg/lab/program_audit.py) checks the training, synthetic, external and prompt hashes against the [study lock](program-lock.json). It never reads model outputs or sends requests.

```bash
python -m projects.eeg.lab.program_audit "$FIXED" "$OUTPUT"
cmp "$OUTPUT" agent-docs/eeg/transfer-study/program-audit.json
```
