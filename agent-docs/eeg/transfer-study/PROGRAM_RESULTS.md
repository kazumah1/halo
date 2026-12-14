# What the query writer learned

A model can write a query that runs cleanly and returns nobody. Our first query writer did that on the first visual request. The analyst specified Pz in the 300–600 ms window of a letter task. The trained model selected Pz, got the subtraction right, checked the trial count and filtered for a feature called `letter`. The database stored `300-600ms`.

That error exposes the boundary of a strong synthetic result. **With an explicit codebook, the trained 4B model completed 141 of 144 paired trials. Without an explicit codebook on the recorded panels, it completed 0 of 180.** The panels also differ in wording, protocols and data. This comparison alone cannot isolate the effect of the codebook.

## Why ask for a query?

Our [direct model](DIRECT_RESULTS.md) struggled to calculate exact differences. We started again from Qwen3-4B-Instruct-2507 and trained a separate rank-64 adapter with Halo on 1,024 synthetic examples. We used the final update, step 256, from one training seed. The submitted spectral adapter stayed unchanged.

This time an analyst asks for one report covering an entire cohort. The model gets a table definition, the common analysis rules and a request. It never sees the participants. A correct query must select the right feature and electrodes, check the minimum count in every selected cell and return a signed difference and decision for every person. SQLite performs the arithmetic. The model gets one attempt, without seeing execution results.

## Explicit codes on synthetic requests

Each of the [48 pairs](PROGRAM_HOLDOUT.md) changes one instruction. Both queries must return every expected value and decision on **two hidden databases each**. Each pair runs three times. The [primary rule](PROGRAM_SCORE.md) accepts bare SQL or a single code block occupying the entire response. Raw-only scoring is a sensitivity check.

| Model | Pairs per pass, each / 48 | Pairs / 144 | Requests / 288 | Raw-only pairs / 144 |
|---|---:|---:|---:|---:|
| Base 4B | 0, 0, 0 | 0 | 0 | 0 |
| Base with worked example | 4, 4, 3 | 11 | 30 | 11 |
| Query adapter | 47, 47, 47 | **141** | **285** | **141** |
| Query adapter with worked example | 43, 43, 44 | 130 | 268 | 130 |
| GPT-5.4 | 44, 44, 45 | 133 | 276 | 133 |
| Claude Sonnet 4.6 | 42, 39, 37 | 118 | 255 | 102 |

Against base, the gain in completed pairs was **97.9 percentage points** (95% bootstrap interval 93.8 to 100). Against base with one worked example, it was **90.3 points** (81.9 to 97.9). The latter comparison improved 44 of the 48 pairs on average and tied four. The bootstrap resamples pairs within edit type and keeps repeats together. It describes variation across these requests, with one training run and one shared task design.

The trained model completed all 36 trials each for electrode, measure and count changes. It completed 33/36 for direction changes. The three missed requests all came from the same item, `prog-312729-41-1`. The query subtracted stage N1 from quiet wake in the intended order but used those descriptions in place of the supplied codes K29 and K21. The error persisted across all three sampling seeds.

The two hosted models received the same synthetic requests and 768-token allowance through OpenRouter. Claude used temperature 0.2. GPT used provider-default sampling with reasoning effort set to none. Their three passes were unseeded. The [full report](results/program.json) counts all length stops, including six for Claude and three for GPT. The comparison concerns this particular SQL contract. It cannot establish a general ranking of the models.

## Recorded measurements without a codebook

All four local conditions scored zero on every panel, including when measured and generated tables were scored separately. The [secondary test](PROGRAM_EXTERNAL.md) used 24 people per cohort. Repeated protocols share measurements.

| Query adapter without example | SQL ran / requests | Returned required subjects and columns | Solved measured table alone | Solved both generated tables alone | Completed pairs on all tables |
|---|---:|---:|---:|---:|---:|
| Visual oddball | 144/144 | 0/144 | 0/144 | 0/144 | 0/72 |
| Auditory oddball | 144/144 | 0/144 | 0/144 | 0/144 | 0/72 |
| Imagined hand movement | 72/72 | 0/72 | 0/72 | 0/72 | 0/36 |

In a [post-hoc text check](PROGRAM_REPRODUCE.md#inspect-the-feature-errors-without-running-sql), all 360 queries put the two conditions in the right order. Every query filtered on feature labels absent from its table. The auditory queries used `125-225ms mean voltage` where the stored value was `125-225ms`. The motor queries used `8-13Hz log power` where the stored value was `8-13Hz`. The analyst's prose left the boundaries of those labels ambiguous. A usable interface needs to tell the analyst and the model exactly how the measurements are named.

## What the controls establish

The [protocol](PROGRAM.md) and [digests](program-lock.json) precede inference. A separate author wrote the synthetic requests before the training generator existed. The training author could see their design. The [overlap audit](PROGRAM_AUDIT.md) found no evaluation question, concrete protocol or complete reference query shared with training. One training answer recurred in validation. All training queries came from one template.

Given the true parameters, that template solved **216/216** requests. Giving it the other member's parameters solved **0/216**. When the parameters are already structured, use the template. The evidence for post-training is in mapping new prose and explicit codes into those parameters. This experiment does not demonstrate raw EEG interpretation, discovery of an analysis method or reliable use on an undocumented database.

[Regrade the archive or repeat the experiment](PROGRAM_REPRODUCE.md)
