# Transfer checks for paired reports

## Protocol fixed before reviewing the new outputs

The [paired study](PAIRED.md) is the primary experiment. These extra checks ask whether the change repairs the original symptom, whether programs work on real measurements, and whether other abilities survive. We will report all three models, even if the list-free control wins. [Prompt fingerprints](../../../projects/eeg/lab/paired_transfer_lock.json) cover every request.

1. Replay all 64 original trial requests, plain and with each of two list orders. Reuse the earlier trial adapter's verified responses. Match seed 1042, batch size 32 and reset sampling for each condition. Count both correct execution and literal switches from the reference SQL to the opposite query. These are known development examples.
2. Use the same 24-person [hand imagery dataset and attribution](../transfer-study/MOTOR.md) as earlier exploratory work. Across C3, C4 and Cz, cross minimum retained counts of 10 and 16, peak-to-peak artifact limits of 100 and 150 µV and mean or peak percentage power change. For each of 24 settings and each of five outputs, cross both directions with both list orders at seed 1042. A block passes only if all four queries work. Check the reference and reversed programs first. No recording values, participant IDs or answers go to the GPU service. The model gets the schema, definitions, condition names and a templated question. Only generated programs run on the real table, offline.
3. Repeat the existing 48 short instruction, knowledge, arithmetic and simulated tool probes at three decoding seeds. These probes can reveal regressions but cannot establish broad preservation.

The recordings and eligibility counts were available during design. For each cue with two valid 2-second windows, one ending at onset and one beginning 0.5 seconds later, integrate Hamming periodogram power in [8, 13) Hz after a 1–40 Hz zero-phase filter. Require a positive baseline and at least 0.5 µV peak-to-peak in both windows. Use the larger window range for the subsequent artifact cutoff. Preserve the recording reference. The rate of correct computations on this reused table is descriptive. These correlated settings give no independent replication of a biological effect. We make no claim about which statistical analysis to choose or what the motor response means.

## Distinguishing language from position

A stricter probe repeats the 32 scenarios with both names in **the same order in the question**. “Compute A minus B” and “Subtract A from B” require opposite answers. We use four phrase families and a neutral instruction to follow the analyst's direction. Each pair occurs with each list order and with or without an irrelevant condition that has real rows in the synthetic table. We reuse report phrasing from training here to isolate subtraction. A deterministic strategy using only name positions can get at most 128/256 requests and zero pairs right. Report both directions correct out of 128 pairs and all eight correct out of 32 scenarios. Include all adapters and the untuned model at seed 1042. This reuses the synthetic cases with [new wording](../../../projects/eeg/lab/paired_language.py), so it measures sensitivity within those cases.

## Pre-specified extension to signed voltages

We added [visual and auditory oddball recordings](../transfer-study/EXTERNAL_ERP.md) from two disjoint groups of 24 participants before reviewing paired model scores. Both groups appeared in earlier research. The model only gets queries about a table with signed baselines. We ask it to “subtract B from A” instead of “A minus B.” Each query has to work independently on two measurement windows, 100–200 and 300–600 ms for visual, 125–225 and 250–350 ms for auditory. Peak here means the largest signed window average across trials after baseline subtraction.

Within each paradigm cross three sites, mean or peak and minimum retained trials of 20 or 35 per condition. Use the larger of ocular and channel peak-to-peak range, a 100 µV cutoff and exclude flat channels as in the original preprocessing. Each of the 12 settings has five outputs, two subtraction directions and both list orders. Report all four variants correct at seed 1042. Include the untuned model as a floor. Only the scoring program accesses the recordings. Different prompts, cutoffs, signed values and signal sources change together, so differences between paradigms do not isolate any single cause.

## Observations

| Study | Earlier | No lists | Balanced |
|---|---:|---:|---:|
| Original questions without list, correct /64 | 57 | 52 | 58 |
| Original questions correct in both orders /64 | 18 | 59 | 62 |
| Correct to reversed after list swap, execution /64 | 44 | 3 | 0 |
| Exact SQL to exact opposite after swap /64 | 42 | 2 | 0 |
| Fixed mention order, both directions /128 | 26 | 90 | 124 |
| Fixed mention order, eight variants /32 | 1 | 13 | 31 |
| Hand imagery, all four variants /120 | 0 | 120 | 3 |
| Visual oddball, all four variants /60 | 12 | 60 | 60 |
| Auditory oddball, all four variants /60 | 12 | 60 | 60 |

The earlier model often produced precisely the reference calculation with the two conditions exchanged. Execution also catches equivalent SQL written differently. The balanced fit passed 252/256 individual fixed-mention tests, compared with 218 for the no-list fit, 90 for the earlier trial fit and zero for untuned. A strategy that follows name positions alone cannot handle both directions when name order stays fixed.

Both new fits handled both oddball tasks. The balanced fit struggled on hand imagery. For instance, its first program required a single condition to equal both “hand imagery” and “left”. A descriptive phrase was mistaken for a label. Only the no-list fit succeeded on all three recording panels. These are repeated computations on reused tables with known formulas. No model saw raw EEG.

At the two cutoffs the imagery protocols retained between 3 and 7 eligible people out of 24. Rebuilding both oddball windows matched all 576 counts and rounded mean voltages from the earlier extraction. Visual retained 18 or 4 of 24 people at minimums 20 or 35. Auditory retained 24 or 23. The small counts make the interval calculation especially unsuitable for biological interpretation. Every tested reference query passed, and reversing the intended contrast failed, on the motor and oddball checks.

A serious cost emerged on short simulated tool arguments. The earlier adapter passed 28/36, the balanced fit 3/36 and the no-list fit 0/36. See the [additional mixed fit](PAIRED_CONTEXT.md) for a response to that problem and the complete probe breakdown.

[Execution scores](paired-transfer-summary.json) · [Fixed mention order](paired-language-summary.json) · [Two-window checks](paired-oddball-summary.json)
