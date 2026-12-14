# When a fixed parser misses the request

We gave each system the same list of valid names. On the earlier generated requests the parser had recovered every setting. On 48 new pairs it solved **26**. The adapter trained on varied requests solved **45** in each pass. The first adapter solved **47**. The systems wrote queries without seeing any participant data. Both questions in a pair had to produce every correct row on two hidden synthetic tables each.

| Method | Field notes | Lab messages | Methods | Complete pairs | Correct requests |
|---|---:|---:|---:|---:|---:|
| Untuned 4B | 0/48 | 0/48 | 0/48 | 0/144 | 0/288 |
| Untuned + example | 0/48 | 0/48 | 0/48 | 0/144 | 5/288 |
| Frozen parser, one pass | 9/16 | 10/16 | 7/16 | 26/48 | 52/96 |
| First SQL adapter | 48/48 | 48/48 | 45/48 | 141/144 | 285/288 |
| Varied SQL adapter | 45/48 | 48/48 | 42/48 | 135/144 | 273/288 |

The [planned comparison](NOTES.md) was varied training against the parser. Averaging three model passes per pair, the adapter gained 19 pairs, lost none and tied 29. The difference was **+39.6 percentage points** (95% paired bootstrap interval +27.1 to +54.2, resampled within edit type). For the first adapter it was +43.8 (+31.3 to +58.3). The difference between varied and first was −4.2 (−12.5 to +4.2). There are 48 distinct pairs. The [machine report](results/notes.json) repeats the same deterministic parser decisions three times for alignment.

## Where each system failed

The parser abstained on 38 of 96 requests. Six of the 58 queries it supplied failed. For example, a sleep diary request asked for the lab night subtracted from the home night, with at least 20 segments at each electrode. Both trained systems wrote the reference calculation on the first pass. The parser declined.

The first adapter produced the right numerical difference on **all 288 requests**. It still failed the same request three times. In [methods item 07](../../../projects/eeg/lab/notes_methods.json), the requested interval was −0.12 through +0.12 for ITPC. Its SQL used ±0.05. For a difference of +0.08 that would change “within tolerance” to “higher”. A check on the arithmetic alone would miss this error.

## What this establishes

We designed this comparison after seeing the parser succeed on the earlier grammar. Before inference we fixed the parser, checkpoints, messages, worked example and scoring in commit `647433a4`. The [overlap audit](notes-audit.json) found no identical question, complete protocol or SQL answer in either training set. All 96 reference answers passed and none passed when swapped within pairs. The SQL structure is deliberately shared. The task tests how well systems map different wording onto one analysis.

Three separate AI agents using the same underlying system wrote these messages with the task specification. They had no prior results or training cases. This leaves substantial uncertainty about real requests. A structured form, a stronger parser or a researcher checking the extracted parameters could change the comparison. The submitted EEG tool model is a different adapter.

[Regrade the saved answers](INDEPENDENT_REPLAY.md) · [Earlier parser comparison](LABEL_BASELINE.md)
