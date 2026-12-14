# When a number is due

The [direct experiment](DIRECT.md) gave the model a table and removed its tools. We wanted to know whether the small model could carry the analysis on its own. We trained a separate adapter from base on 1,024 synthetic examples. The submitted spectral weights stayed fixed.

## The gain was concentrated in low-count examples

On [72 independently written table pairs](HOLDOUT.md), two questions referred to the same table. The direct adapter answered both correctly in **9/216** paired trials. Base finished **0/216**. Only three tables improved across the three seeds. The stratified bootstrap interval for the gain spans 0.0 to 9.7 percentage points. All three variants of the interface are in the [full report](results/direct.json).

| Model | Both answers / 216 | Correct plan / 432 | Correct difference / 324 eligible | Entire answer correct / 108 insufficient |
|---|---:|---:|---:|---:|
| Base 4B | 0 | 326 | 3 | 2 |
| Spectral adapter | 0 | 301 | 3 | 3 |
| Direct adapter | 9 | 219 | 3 | 49 |
| No insufficient examples | 0 | 272 | 3 | 0 |
| Untuned sparse 30B | 3 | 382 | 1 | 32 |

The direct adapter found exactly the right failing rows in 85/108 requests that lacked enough evidence. Only 49 of those met every requirement. On the other 324 requests, it withheld a result 36 times and produced just one fully correct answer. Its plan accuracy fell relative to base. A checklist left it at 9 completed pairs. Switching to JSON input reduced that to five.

In the [training control](ABLATION.md) we changed the counts and targets in 312 demonstrations, leaving all examples eligible for a number. That model missed every required refusal and never refused on eligible items. It still got three eligible differences right. The contrast supports learning when to flag insufficient evidence. It also changes the distribution of counts and answers, so it cannot isolate a single mechanism.

## Previously recorded signals

All entries below are completed pairs out of 72 trials per panel. Each row uses 24 participants and three sampling seeds. The last two columns split the **direct adapter's individual requests** by eligibility. The two motor rows reuse people and trials.

| Panel | Base | Spectral | Direct | Control | 30B | Eligible | Insufficient |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Visual oddball](EXTERNAL_ERP.md) | 0 | 0 | 48 | 0 | 12 | 24/48 | 96/96 |
| [Auditory oddball](EXTERNAL_ERP.md) | 0 | 0 | 36 | 31 | 11 | 66/138 | 6/6 |
| [Imagined hand movement](MOTOR.md) | 1 | 0 | 34 | 0 | 3 | 18/36 | 85/108 |
| [Same trials, common average](MOTOR.md) | 0 | 0 | 30 | 0 | 0 | 49/90 | 51/54 |
| [Resting power](LEMON.md) | 0 | 0 | 3 | 0 | 0 | 0/138 | 6/6 |

Most visual requests failed the minimum count. Presenting their aggregate success rate as numerical accuracy would be misleading. Conversely, most auditory requests qualified. On both oddball panels the two direct training variants solved exactly the same number of eligible requests. These are summaries extracted by code. We cannot establish whether a backbone encountered these datasets in pretraining.

## Larger models and answer format

The [OpenRouter comparison](FRONTIER.md) ran the plain synthetic table task and two planning tasks three times per model, with no participant data. GPT-5.4 completed 86/216 table pairs and selected all 432 plans. Claude Sonnet 4.6 returned no strict JSON answers. It often explained the calculation before giving its answer. Sixty-four of 432 responses reached the token cap.

We therefore applied a [post hoc format check](ENVELOPE.md) to every model. Accepting one terminal JSON object without changing its fields raised Claude to 160/216. GPT stayed at 86 and the direct adapter at nine. See the [per-pass counts and format checks](results/envelope.json). We would use a hosted model for this task if the data policy allowed it and accuracy were the only requirement. For numerical reporting we would still execute the arithmetic directly.

On the [one-response planning task](PLAN_CONTROL.md), the spectral adapter completed 42/72 original pairs and 33/72 new-wording pairs. Untuned 30B completed 30 and 58. With terminal JSON accepted, both hosted models completed 54 and 66. Those tasks ask the model to convert seconds to windows itself. Scores are not interchangeable with multi-turn outcomes.

## Provenance

All local arms completed 2,304 requests. A launcher collision interrupted the 30B client. We retained the first 442 verified records and generated the remaining 1,862 on the same pinned model revision and settings on a new H200. The GPT table study retried a transport failure. No completed model answer was replaced. The 1,440 completed hosted calls reported $5.8319445 in usage. Provider sampling differs from the local runs. See the [offline verifier and fresh-run instructions](DIRECT_REPRODUCE.md), [file hashes](direct.sha256) and [interactive answer archive](space/tables.html).
