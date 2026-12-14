# What changed when the query writer could see the labels?

A real table can store a measurement as `8-13Hz` even when a researcher calls it “8-13Hz log power”. We tested two ways to bridge that gap. We trained a second model with more varied literal names and directions. Separately, we gave each model an inventory of *all* labels in the database. The inventory includes alternatives, gives no counts or values and stays identical across the two requests in each pair.

The stronger intervention depended on the request. **On new synthetic questions, varied training improved unaided completion from 96 to 141 out of 144. On previously seen study protocols, the first adapter with a label list was the most reliable.** It completed all 180 pair trials. The varied adapter still invented feature names in the motor task.

## New requests

A separate author wrote [48 new pairs](PROGRAM_BLIND.md) covering sentence completion, face perception, working memory and response monitoring. The author knew the first experiment had exposed a problem with field names. We fixed the [training generator](../../../projects/eeg/lab/program_varied.py), [inputs](varied-lock.json) and [comparison](VARIED.md) before follow-up inference. We used 605 new-style and 419 original-style examples and the same update count as before. No complete question, reference query or protocol in either fit or development split matched these requests. Neither fit targeted any of the twelve named features. Both fits used the same SQL template. See the [overlap audit](VARIED_AUDIT.md).

The model writes one query per request. Both queries must give the exact report for every subject on each of two hidden databases. A single mistake loses the pair. There are three sampling seeds per pair. Columns in parentheses show the number of correct individual requests out of 288.

| Qwen3-4B | Plain pairs (requests) | With labels, pairs (requests) |
|---|---:|---:|
| Untuned | 0/144 (0) | 0/144 (0) |
| Untuned with a worked example | 0/144 (0) | 1/144 (10) |
| First SQL adapter | 96/144 (197) | 138/144 (279) |
| Varied SQL adapter | **141/144 (282)** | **141/144 (282)** |

The planned plain comparison against untuned with an example improved by 97.9 percentage points. The 95% paired bootstrap interval was 93.8 to 100 points. Against the first SQL adapter, the improvement was 31.3 points [16.7, 45.8]. Sixteen distinct pairs improved and one regressed. With the inventory, the difference between adapters shrank to 2.1 points [0.0, 6.3]. We resampled pairs within edit type 10,000 times, keeping each pair’s three repetitions together. These intervals describe variation across the generated pairs. Shared wording and a single training seed limit what they tell us about new labs or retraining.

The varied adapter completed 47/48 on every seed. For the count edit in pair 26 the request explicitly said “left minus right” and listed neutral versus fearful. The model subtracted neutral from fearful on both sides of that pair, across all three seeds. It would have reversed the reported effect.

### Hosted context

On one plain pass each, Claude Sonnet 4.6 completed 39/48 pairs (82/96 requests) and GPT-5.4 completed 33/48 (71/96). The predeclared grader accepts one whole SQL code block. Raw SQL only would give Claude 11/48, GPT 33/48 and identical local scores. The models have different decoding settings. A single pass and the narrow fixed template do not support a broad ranking. Neither provider received study measurements.

## Reused protocols on recorded measurements

Earlier failures on these panels informed the intervention. This is a diagnostic on 60 previously tested protocol pairs across three sampling seeds. The same 24 people recur within each panel. A query must pass on the actual cohort **and** the generated counterfactual inputs. Each cell shows plain → with labels.

| Model | Visual, 72 trials | Auditory, 72 | Motor, 36 | Total, 180 |
|---|---:|---:|---:|---:|
| Untuned | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| Untuned with one example | 0 → 0 | 0 → 8 | 0 → 0 | 0 → 8 |
| First SQL adapter | 0 → 72 | 0 → 72 | 0 → 36 | **0 → 180** |
| Varied SQL adapter | 0 → 72 | 0 → 72 | 0 → 20 | **72 → 164** |

Recorded-only and counterfactual-only pair counts were identical to the combined counts except for the untuned example with labels on auditory requests. It passed 25/72 on the recordings alone and 8/72 with the extra checks. A correct result on a particular group can hide a wrong program.

The varied model missed the requested feature name on all 144 auditory and 72 motor requests without the inventory. With labels it still missed 22 of the 72 motor requests. For instance, it filtered on `8-13Hz log power` when only `8-13Hz` existed. Running successfully is an inadequate safety check. A practical review would compare selected labels and output coverage against the source before using a result.

## What to use

If you already have structured inputs, supply them to a tested query template. If you need natural language, expose the available field names and check the direction of the contrast. The narrower first fit benefits most from that intervention. We did not use this observation to change the selected tool adapter or choose its score. The query writers operate on prepared tables. They cannot identify physiological events in a waveform.

[Plain results](results/varied-plain.json) · [Label inventory results](results/varied-dictionary.json) · [Scoring and training instructions](VARIED_REPRODUCE.md) · [Original failure](PROGRAM_RESULTS.md)
