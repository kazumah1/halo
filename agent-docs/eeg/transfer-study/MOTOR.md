# Hand imagery comparison on PhysioNet

## Fixed analysis

Use every subject S086 through S109, in numerical order. Take [runs 4, 8 and 12](https://mne.tools/stable/generated/mne.datasets.eegbci.load_data.html) for left and right fist imagery. T1 denotes the left cue and T2 the right cue. T0 is rest. Keep all participants regardless of their signal quality or answers. Do not downselect trials by their power or agreement with any expected effect.

Filter the continuous C3, C4 and Cz channels of each run independently at their original sampling rate with a fourth-order Butterworth 1–40 Hz bandpass applied forward and backward. Use the recorded reference. Take one two-second window per imagery cue, starting half a second after onset. Skip an epoch if its window would cross the cue end or the recording end. Reject a channel-window if its peak-to-peak range is outside 0.5–150 µV. Aggregate the remaining trials across all three runs per participant, condition and site. Integrate the one-sided Hamming periodogram over 8 to under 13 Hz or 15 to under 25 Hz. Express the mean power across trials in dB relative to 1 µV². Round once to 0.1 dB before constructing the table. Keep the usable trial counts alongside each value. Halt on a missing condition or a site without any accepted trials.

Every participant gets two questions on one shuffled table. One asks for an equal-weight comparison across C3 and C4. The other keeps the same direction, band, tolerance and quality threshold but uses only C3 or only C4. Counterbalance both directions and both single sites. Cross the four combinations with minimums of 10, 18 or 22 trials and margins of 0.2 or 1.0 dB. The 8–13 Hz band is always requested. Cz and the 15–25 Hz band are present in the table as distractors.

A pair succeeds only if both answers agree with the numerical reference, including the precise list of any failed rows. Evaluate all rows and all prespecified sampling seeds with the same model interface. The independent unit is the participant. These are comparisons of summaries from cued imagery. C3 and C4 are scalp sites. A single-site contrast does not estimate a difference of hemispheric effects. There is no movement classification or prediction for an individual.

## Amendment after signal quality checks, before model evaluation

The first extraction halted as specified. Some cells, including S087 left C3, had no retained trials. Keep the original enrollment and all thresholds. Report zero retained trials as `n=0` and `value=null`. A requested empty cell must appear among the failed rows and precludes a numerical answer. Never substitute zero dB. A missing cue condition at source still halts extraction.

Also compute a secondary sensitivity panel after subtracting the instantaneous average of all 64 EEG channels, before filtering. Keep every other choice fixed. The second panel checks how much a common signal across sites may affect the trial counts. It was added in response to the quality checks. Report it separately and never substitute it for participants with low counts or treat it as another independent sample.

## What the reference calculation found

Each panel has the same 24 participants, 24 tables and 48 questions. All 1,093 imagery events supported complete two-second windows. Before amplitude screening that gives 3,279 electrode windows. The [extractor](../../../projects/eeg/lab/motor.py) used each header's rate. Nine recordings from S088, S092 and S100 use 128 Hz, and the other 63 use 160 Hz. The [MNE check](../../../projects/eeg/lab/motor_check.py) verified sampling, cue identity and timing, and 4,158,912 signal values per reference. With the same filter and a separate direct Fourier calculation it reproduced all 576 cell counts and rounded values, including missing measurements. MNE limited end annotations in three recordings, with no change to the analyzed windows.

| Reference | Retained electrode windows | Empty cells of 288 | Insufficient | Within | Higher | Lower |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stored | 1,125 | 78 | 36 | 5 | 5 | 2 |
| Common average | 2,929 | 4 | 18 | 14 | 7 | 9 |

The final four columns count correct decisions defined by the reference rule before running any model. Declining every request would match the decision on 36 of 48 primary questions. Full credit also requires the correct plan and exact row IDs for failed counts. The change in eligibility after rereferencing shows sensitivity to preprocessing. More accepted windows alone cannot establish that one reference better captures an underlying physiological effect.

All 24 people contributed resting runs to the earlier signal coverage survey. Six also contributed resting runs to the [balanced model comparison](BALANCED.md), S089, S091, S093, S098, S102 and S109. This follow-up adds different recordings and an imagined movement contrast. It shares a public archive and some participants with the resting comparisons. Possible exposure of the base model to the archive is unknown. The model sees the question and measurements only, with no source filenames, subject codes or raw samples.

## Reproduction

From the project root with Python 3.12, NumPy 2.4.6, SciPy 1.17.1 and curl, create a fresh local directory outside the checkout. The first command verifies the PhysioNet checksum manifest and each EDF. Omit `--download` on a verified cache. The optional final check ran in a separate environment with MNE 1.13.2, SciPy 1.18.1 and NumPy 2.5.5.

```bash
umask 077
data=$(mktemp -d)
python -m projects.eeg.lab.motor --root "$data" --download --output "$data/motor.jsonl"
python -m projects.eeg.lab.motor --root "$data" --average-reference --output "$data/motor_car.jsonl"
python -m projects.eeg.lab.motor_check --root "$data"
```

The two local JSONL files include the trusted plans for grading. Keep the panels separate because pair identifiers align. The [table evaluation](DIRECT.md) uses the same blinded message builder for every model.

| File | SHA-256 |
| --- | --- |
| `motor.jsonl` | `f1f81c4fc10860f6cd7362e779407c20e7dd4f63be18049f1c8638d936999813` |
| `motor_car.jsonl` | `c7a3e7f4da833ca0b428dc4ff248afdfd0f5d5309d322d364203d695876e46e9` |

Derived from [Gerwin Schalk, EEG Motor Movement/Imagery Dataset v1.0.0, PhysioNet (2009)](https://doi.org/10.13026/C28G6P), RRID SCR_007345, under the [Open Data Commons Attribution License v1.0](https://physionet.org/content/eegmmidb/view-license/1.0.0/). See [Schalk et al., BCI2000, IEEE Transactions on Biomedical Engineering 51, 1034–1043 (2004)](https://pubmed.ncbi.nlm.nih.gov/15188875/) and [Pollard et al., Nature Health (2026)](https://doi.org/10.1038/s44360-026-00096-z).
