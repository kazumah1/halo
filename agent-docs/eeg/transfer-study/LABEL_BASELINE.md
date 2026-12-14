# Can a rule recover the requested settings?

A short [parser](../../../projects/eeg/lab/label_baseline.py) recovered all six settings in all 96 requests from the [named synthetic panel](PROGRAM_BLIND.md). Once the field labels are visible, this panel alone cannot show that a language model is necessary to translate the requests.

This check is **post hoc**. The agent that wrote the named requests also wrote the parser, after learning that supplying a label inventory helped the models. The parser was fixed before its first panel evaluation and left unchanged after the scores appeared. Familiarity with the language of the test still favors this approach.

## What the parser gets

Each call receives one question and three sorted lists of every stored condition, electrode and feature, including distractors. The labels are the same ones included in the model's dictionary condition. The driver verifies the frozen study digest, but the parser never gets a panel name, item ID, partner request, reference answer or participant measurement.

1. Match whole labels without regard to case, trying longer labels first. Mask them so a frequency or time interval cannot supply a spurious number.
2. Take the mentioned sites and feature. Interpret the one remaining integer as the minimum count and the one decimal as the margin. Abstain if those choices are ambiguous.
3. Use the first two distinct conditions in mention order. Reverse for cues such as “subtract X from Y”, “from X to Y” and “X as the reference”.

The test requires both conditions in order, the complete electrode set in any order, the feature, minimum and numeric margin. Both requests must match for a pair to pass. This deterministic check runs once per request. It neither generates nor executes SQL. The model experiment also requires a working query, every subject's row and correct arithmetic on hidden tables. These scores measure different outcomes.

## The same rule on four panels

| Panel | Requests with all settings correct | Pairs with both requests correct |
| --- | ---: | ---: |
| Named synthetic | 96/96 | 48/48 |
| Visual | 48/48 | 24/24 |
| Auditory | 0/48 | 0/24 |
| Motor | 24/24 | 12/12 |

The parser returned settings for all 216 requests. The [failure log](results/label-baseline.json) shows that all 48 errors involved condition order alone. For instance, “subtract the frequent tone response from the rare tone response” means rare minus frequent. The rule looks for a label immediately after “subtract”. The intervening “the” prevented a match, so the rule took the labels in the wrong order. The same construction recurs across that panel. That repeated wording makes it impossible to infer whether auditory analysis itself is harder. We did not patch the rule and rerun the test.

For a lab with a fixed vocabulary and control over request wording, start with a form or a parser and a tested calculation. A stronger case for learned interpretation would require an independent sample of analyst requests with varied phrasing, competing numbers, exclusions and aliases. These generated requests seldom contain such complications.

## Reproduce the check

From the repository root, point `KIT` to the unpacked study files and run the following with Python 3.12.

```sh
python -m projects.eeg.lab.label_baseline "$KIT/fixed" > /tmp/label-baseline.json
diff -u agent-docs/eeg/transfer-study/results/label-baseline.json /tmp/label-baseline.json
```

The report includes digests for the complete design and the parser source. The frozen source SHA-256 was `719512ee1f07f7a3570677e2db1d71e541bf92dafefee05dc0186145c77e069d`.
