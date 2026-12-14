# Compare one hosted pass on the interactive checklist

This exploratory check asks whether a larger general assistant can follow the same tool protocol. Each model receives the same 48 analyst requests, arranged in pairs on 24 synthetic recordings. The model can inspect a recording, check quality, commit a plan, compute the result and submit it. Only the local evaluator accesses the recording arrays. The hosted provider receives the conversation, including tool outputs, together with the tool definitions.

## Regrade the archives

Run the [offline comparison](../../../projects/eeg/lab/native_compare.py) from the checkout root inside the [pinned Halo evaluator image](../release/evidence/replay-protocol.json). Use the `inputs` directory from the [judge kit](JUDGE.md) as `KIT`. Set `ARCHIVE` to the directory containing the hosted `checklist-results.json` and `checklist-trajectories.jsonl`. Keep the [transport receipt](../../../projects/eeg/lab/native_transport.py) `run.json` alongside them when available. Choose a new output filename.

```bash
python -m projects.eeg.lab.native_compare "$KIT" "$ARCHIVE" /tmp/native-comparison.json
```

The command checks the cohort, requests, locked checklist and tool definitions. It verifies the local archives against the [original results](results/synthetic.json) and the hosted file digests against the transport receipt if present. It rejects missing generations and disagreements between results and trajectories. It replays accepted tools, maps fresh receipt IDs to their archived counterparts, resubmits the recorded answer and checks the verifier's success, reward and reason. Rejected calls contribute to the error analysis. Exact replay of the recorded numerical outputs depends on the pinned environment. We observed last-digit differences on a Mac.

## Interpret the counts

Under `results`, compare `openai/gpt-5.4` to `base`, `original` (step 24) and `candidate` (step 64). For every metric use 48 as the denominator under `episodes` and 24 under `pairs`. A pair passes only when both requests pass for the same recording. The `by_relation` breakdown separates edits to the request. Read `matched_pairs` for the numbers of recordings passed only by the hosted model, only by each local model, or tied.

| Field | What counts |
| --- | --- |
| `native` | The evaluator accepted the submission, including successful responses after the standard reminder. |
| `native_direct` | A native success without the reminder. |
| `correct_plan_committed` | The model committed the requested plan. |
| `correct_decision_reached` | Tool evidence reached the right outcome even if submission later failed. |
| `verbatim_direct` | The [first JSON sensitivity check](../../../projects/eeg/evaluation/text_recovery.py) tries the first standalone text answer as a submission without adding missing fields. If it cannot record that object, it counts direct native success. |

The sensitivity check can lose a native success. A recorded wrong JSON answer ends the attempt. `failure_causes` assigns one cause per native miss. `attempted_plan_errors` counts fields across plan attempts, including attempts the model later corrected. Multiple fields can be wrong in one attempt. `tool_attempts` is a call count.

## Limits

Qwen contributes just its seed 1042 pass here. The hosted request uses GPT-5.4 with reasoning effort set to none, a 1,024-token turn cap subject to the remaining episode budget, and provider sampling defaults. The transport requests seed 1042 where supported. There is no hosted checkpoint or sampling attestation. The local rollout configuration describes the evaluator client and does not establish the provider's temperature, top-p or serving engine. This comparison matches tasks. One pass cannot establish a stable ranking, sampling equivalence or a cost advantage.
