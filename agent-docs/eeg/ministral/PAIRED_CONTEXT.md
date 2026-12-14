# Does background information distract the model?

The balanced model treated “hand imagery” as a condition in some failed queries. The per-person and group reports sometimes contained mutually exclusive filters. We also observed a decline in short tool-argument probes. The following experiment is a response to those failures. The three recording tests and all existing questions are development checks for this revision.

We committed the [new training mix](../../../projects/eeg/lab/paired_context_fit.py) before importing [32 independent new requests](../../../projects/eeg/lab/paired_context_voice.json). A separate AI writer had the task distribution, definitions and schema but no access to this repository, model outputs or training examples. The 64 names are distinct and absent from the new training set. Each request appears with both orders of an irrelevant condition list and with or without one sentence of experiment background. Neither the background nor its absence changes the answer. This is a fixed-schema test of following the requested analysis.

We compare balanced, the subtraction language fit and one mixed fit. The mixed fit uses the language curriculum, adds single-word labels and incidental study context and replaces 32 training quartets with 128 short synthetic non-EEG tasks. All use seed 42 and 256 updates. These changes vary together. Differences do not estimate the isolated effect of any one ingredient.

We count sets of four correct programs on four synthetic tables at each of 1042, 1043 and 1044. Report all 96 sets and separate person and group results. Use paired resampling by scenario. We also replay the same 64 original prompts, hand imagery, both oddball tasks and general probes. Include untuned general probes under the same settings. All gains or losses on the original material remain descriptive. [Input fingerprints](../../../projects/eeg/lab/paired_context_lock.json).

## Fresh questions about study background

| All four correct | Balanced | Language | Mixed |
|---|---:|---:|---:|
| Person /48 | 48 | 48 | 48 |
| Group /48 | 45 | 48 | 42 |
| Overall /96 | 93 | 96 | 90 |
| Seeds 1042, 1043, 1044 /32 | 31, 31, 31 | 32, 32, 32 | 30, 30, 30 |
| Individual queries without background /192 | 186 | 192 | 180 |
| Individual queries with background /192 | 187 | 192 | 180 |

No model lost a correct answer when we added the sentence. This panel failed to reproduce the original error. The mixed fit did slightly worse overall. The estimated difference against balanced was −3.1 percentage points (paired scenario bootstrap 95% interval −12.5 to +6.3) and against language −6.3 points (−15.6 to 0). These 32 scenarios cover a single direction each. The [shared study](PAIRED_JOINT.md) changes direction too.

## Reused questions and recordings

| Complete sets | Earlier trial | No lists | Balanced | Language | Mixed |
|---|---:|---:|---:|---:|---:|
| Original questions without a list /64 | 57 | 52 | 58 | 61 | 56 |
| Original questions with both orders /64 | 18 | 59 | 62 | 63 | 64 |
| Correct → reversed on swapping the list /64 | 44 | 3 | 0 | 0 | 0 |
| Hand imagery /120 | 0 | 120 | 3 | 4 | 120 |
| Visual oddball /60 | 12 | 60 | 60 | 0 | 14 |
| Auditory oddball /60 | 12 | 60 | 60 | 0 | 60 |

On the motivating task the mixed fit produced the exact reference query for both orders on all 64 questions. Without a list, the earlier model still got one more right. The language fit reversed the same original question in both orders. A stable answer can still have the wrong sign.

The recording tasks use the [same settings, windows and participants](PAIRED_TRANSFER.md). Motor and oddball blocks require four correct programs each. A group label can still distract these models. For example, one language query filtered on “visual oddball” and “target” instead of “target” and “standard”. Of 240 individual visual queries from the mixed model, 46 included “visual oddball” as a condition. The language model’s synthetic score of 96/96 would have missed this problem entirely. The simplest new fit, the no-list control, passed all recording blocks. This comparison cannot show generalization to new studies.

## General probes

| Correct /36 | Untuned | Earlier trial | No lists | Balanced | Language | Mixed |
|---|---:|---:|---:|---:|---:|---:|
| Instruction following | 18 | 14 | 9 | 15 | 9 | 26 |
| General knowledge | 27 | 24 | 30 | 24 | 26 | 28 |
| Arithmetic | 4 | 3 | 3 | 6 | 3 | 7 |
| Simulated tool arguments | 0 | 28 | 0 | 3 | 0 | 36 |

Each row repeats twelve short questions at three decoding seeds. The language rerun reproduced all 144 saved responses byte for byte. The apparent tool regression was relative to the earlier **adapter**. Untuned scored zero under this scoring and sampling setup. The mixed recipe deliberately includes simple tasks of these kinds. It improved these specific probes, especially tool arguments, but arithmetic remains weak and broad retention is unproven.

[Context scores](paired-context-summary.json) · [Recording and probe scores](paired-context-transfer.json) · [Reproduce](PAIRED_REPLAY.md)
