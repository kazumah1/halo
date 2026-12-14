# Cohort queries on frozen EEG measurements

This secondary, post-hoc check asks whether one generated query implements an analyst's protocol for an entire cohort. Earlier evaluations gave the model one person's measurements at a time. Here the model receives a new request and the shared schema. The evaluator alone sees the measurements, subject aliases and scoring fields. A correct query must return all 24 people, including those with too few usable trials.

## Inputs and overlap

Pass the directory containing `visual.jsonl`, `auditory.jsonl` and `motor.jsonl` to `projects.eeg.lab.program_external.cases(root)`. The loader checks the SHA-256 digests in the [oddball](EXTERNAL_ERP.md) and [motor](MOTOR.md) extraction notes after serializing each JSON object with sorted keys and a newline. Formatting differences are harmless. Changing the measurements or criteria fails the check.

The two oddball cohorts come from OpenNeuro ds006018 v1.2.2. They share a study and have different participants. The motor panel uses the stored reference from PhysioNet EEGMMIDB v1.0.0. All 24 motor participants also contributed resting recordings to the earlier coverage survey, including six in the balanced comparison. These panels reuse earlier evaluation measurements and criteria. The new task tests cohort-wide execution on hidden measurements. It cannot establish generalization to unseen participants, new recording sources or raw EEG processing.

Each cohort has 288 rows. Each of the 24 local aliases S01 through S24 has two conditions, three sites and two measures. Aliases have no cross-panel meaning. Counts, missing values and one-decimal measurements remain unchanged. For each requested site and condition, check the minimum count before computing the difference. Give every site equal weight, round the signed difference to four decimal places and include both margin endpoints in the within category. A failed count yields a null difference and an insufficient decision.

## Protocols and shared answers

Each visual pair compares Pz alone with the mean of Cz and Pz. Each auditory pair reverses the subtraction. The original motor pairs repeat a bilateral request across participants. Here the two existing single-electrode requests form a C3 versus C4 pair at fixed direction, count and margin. This keeps each protocol once. No protocol was removed for its expected answer.

| Cohort | Pairs | Protocols | Distinct full answers | Numeric rows | Insufficient rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Visual | 24 | 48 | 40 | 448 | 704 |
| Auditory | 24 | 48 | 36 | 1,080 | 72 |
| Motor | 12 | 24 | 18 | 124 | 452 |

All 60 pairs change the expected answer for at least one person. Across pairs, 26 sets of two different margins produce identical 24-person answer tables. That leaves 94 distinct full answers across 120 protocols. A query using a wrong margin can therefore match every observed row. Report cohort and pair success separately from row accuracy. The same three tables support all requests, so neither the 120 protocols nor their 2,880 output rows constitute independent samples.
