# Does training still help with the same checklist?

This prospective development study follows the 24-recording [fixed-adapter test](fixed-adapter.md). In that test, 14 of 17 adapter failures ended at the tool limit. The model tried to abstain without a committed plan ID after computing a spectrum. The existing checklist distinguishes that case from an early QC failure. We test whether providing it to the adapter improves end-to-end performance.

## Design locked before generation

Use a new draw from the fixed-adapter generator with integer seed 731215. Stop on any exact match against the training exclusion index and disclose any rejected seed. Use eight recordings per relation, two requests each. Keep the seed-42 step-24 adapter, base revision, v4 evaluator, budgets and sampling settings from the fixed-adapter study. Run both models under both the ordinary prompt and the unchanged v2 checklist. Use sampling seeds 1042, 1043 and 1044 in every condition. Score all 576 episodes. No selective retries. An incomplete run cannot support the planned comparison.

The **primary contrast** is the adapter minus the base with the identical checklist and native submission requirement. Both requests on a recording must pass in the same repetition. The **practical comparison** is that same adapter against the checklist base with verbatim JSON submission before a reminder. Report both even if they disagree. Also show both models under the ordinary prompt, the effect of adding the checklist to the adapter, client recovery under each prompt, decisions reached and truncations. Client policies replay saved turns offline. No model receives answers or pair membership.

Average over repetitions within each recording, then resample whole recordings within relation for 10,000 paired bootstrap draws with seed zero. Intervals describe the 24 independent synthetic recordings. Secondary analyses are exploratory. This test changes the prompt only. It cannot show a change in weights or replace either locked evaluation.

## Results

We recorded the design at `67424363` before generating seed 731215. No draw was rejected. All six exact overlap counts were zero. One scheduling error and one image pull failure preceded a timed-out run. That run finished the first arm and lost 40 generations in the second. We excluded the whole attempt, kept its logs separately and restarted all 12 arms with the same data and a longer time limit. The table uses the complete restart only, with 576 of 576 graded episodes and no generation errors.

| Model and prompt | Pairs at 1042 | 1043 | 1044 | Native total | Native without reminder | Verbatim JSON without reminder |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 14 | 13 | 17 | 44 | 5 | 7 |
| Adapter | 15 | 13 | 13 | 41 | 41 | 41 |
| Base with checklist | 1 | 2 | 1 | 4 | 4 | 57 |
| Adapter with checklist | 20 | 19 | 20 | 59 | 59 | 59 |

Each seed has 24 trials per arm. A pair needs two successes in the same trial. In the last column, the client accepts a native submission or attempts to submit the first standalone JSON reply unchanged, before any reminder. This is an offline replay of the observed responses.

| Pair contrast, candidate minus comparator | Difference in percentage points | 95% interval |
| --- | ---: | ---: |
| Both use checklist and native tools, adapter minus base (primary) | +76.4 | +61.1 to +90.3 |
| Checklist adapter through tools minus checklist base with verbatim submission (practical) | +2.8 | −9.7 to +15.3 |
| Both use checklist and verbatim submission, adapter minus base | +2.8 | −9.7 to +15.3 |
| Both use ordinary prompt and native tools, adapter minus base | −4.2 | −23.6 to +15.3 |
| Same adapter through tools, checklist minus ordinary prompt | +25.0 | +16.7 to +31.9 |

Under the practical comparison, the adapter did better on three recordings, worse on two and tied on 19, after averaging over sampling seeds. These data leave room for a meaningful advantage in either direction. With the ordinary prompt the adapter lost three pairs in total, even though it reached the correct decision on both requests in 60 trials against 50 for the base.

| Per arm, out of 144 episodes | Native successes | Correct decision reached | Truncated |
| --- | ---: | ---: | ---: |
| Base | 109 | 116 | 3 |
| Adapter | 110 | 129 | 19 |
| Base with checklist | 20 | 125 | 0 |
| Adapter with checklist | 130 | 130 | 1 |

### Where the gain came from

Each relation has 8 recordings and 3 sampling seeds. With the adapter, the checklist raised success from 5 to 23 of 24 pairs when the minimum evidence changed. Net totals stayed at 15 on rewordings and 21 on reversals. The corresponding base checklist totals after verbatim submission were 20, 15 and 22.

In a post hoc examination of the 144 matched adapter requests, the checklist turned 21 failures into successes and one success into a failure. On 19 failed ordinary-prompt episodes, the first attempt to submit after an insufficient-clean-windows measurement omitted the committed ID by setting plan_id to null and the episode ran out of tool calls. The same request and seed passed with the checklist in 18 of those cases. Of 14 checklist-adapter failures, 13 had an incorrect plan. These counts identify where behavior changed. The checklist has multiple instructions, so this experiment cannot isolate a single sentence as the cause.

## Reproduce and audit

Follow the [fixed-adapter host setup](fixed-adapter.md). Set MODEL_DIR to the model snapshot and use a new scratch path. The original run used a protected Hugging Face H200 server with the pinned Halo evaluator running separately. The command below puts both images on one Docker host. Its input checks passed. Live execution on that topology remains unverified.

```bash
python3 -m projects.eeg.halo.replay_fixed --model "$MODEL_DIR" --scratch "$NEW_SCRATCH" --fresh-seed 731215 --cross-prompts
```

The [four-arm report](evidence/checklist-transfer.json) records both dataset digests, trajectory hashes, all six client outcomes and recording-level uncertainty. In `clients.pair_trials`, each row describes one recording and seed. Each model lists the rules under which both requests passed. An empty list means neither the native nor any replayed policy solved the pair. The recording numbers are local to this study.

Recount the results without a model or GPU from the repository root.

```python
import json
from pathlib import Path

report = json.loads(Path("agent-docs/eeg/release/evidence/checklist-transfer.json").read_text())
rows = report["clients"]["pair_trials"]
assert len(rows) == len({(r["recording"], r["seed"]) for r in rows}) == 72
for arm, outcomes in report["clients"]["counts"].items():
    for rule, expected in outcomes["pairs"].items():
        assert sum(rule in r["solved"][arm] for r in rows) == expected
    print(arm, outcomes["pairs"])
```
