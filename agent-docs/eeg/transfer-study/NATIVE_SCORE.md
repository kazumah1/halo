# GPT-5.4 and Qwen3-4B on the interactive checklist

This exploratory check asks whether a larger general assistant can follow the same tool protocol. Within each panel, each model receives the same 48 analyst requests, arranged in pairs on 24 synthetic recordings. The model can inspect a recording, check quality, commit a plan, compute the result and submit it. Only the local evaluator accesses the recording arrays. The hosted provider receives the conversation, including tool outputs, together with the tool definitions.

## What changed across passes?

On the original synthetic panel, GPT-5.4 and the step-64 adapter each completed **23 of 24 pairs and 47 of 48 requests on every pass**. They failed on different recordings. Qwen always put eyes closed first when the request made it the reference, reversing the requested ratio. GPT-5.4 chose the four-electrode posterior group instead of the two occipital electrodes once per pass. These are substantive analysis errors even though both models used the submission tool correctly.

Each cell gives the number of pairs completed out of 24. Every model received the checklist. Only the JSON column accepts a standalone answer in place of the submission tool.

| Panel and Qwen seed | Base | Base with first JSON | Step 24 | Step 64 | GPT-5.4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original 1042](results/native-synthetic-1042.json) | 2 | 18 | 20 | 23 | 23 |
| [Original 1043](results/native-synthetic-1043.json) | 2 | 18 | 20 | 23 | 23 |
| [Original 1044](results/native-synthetic-1044.json) | 3 | 17 | 19 | 23 | 23 |
| [New wording 1042](results/native-blind-1042.json) | 2 | 17 | 21 | 21 | 22 |

The [follow-up plan](NATIVE_COMPARE.md) came after the first GPT-5.4 pass and all local results. Repeats use the same 24 recordings and requests. The three passes give 69/72 pair completions each for step 64 and GPT-5.4, but only 24 distinct pairs. The base model completed 7/72 via the tool and 53/72 when a client could record its first JSON answer. That comparison puts a substantial part of the improvement down to correct delivery of an answer.

On the [wording challenge](BLIND.md), GPT-5.4 passed 45/48 requests and step 64 passed 44/48. Each committed the correct plan on both requests for 22/24 recordings. GPT-5.4 alone completed two pairs and step 64 alone completed one. We ran the hosted model once on this panel.

Reading those errors after scoring revealed a sharp dependence on phrasing. GPT-5.4 missed all three requests phrased “from X to Y” and no others. It treated X as the numerator. The verifier treats X as the starting value and Y as the numerator. That wording can be ambiguous. Step 64 handled all three, but missed all three asking for a contrast “using the former as baseline.” Its other failure came from repeating a tool call after a plan error. We kept all four failures and all three hosted errors in the counts. These repeated phrases make a difference of one pair particularly weak evidence for ranking models.

## Regrade the archives

Run the [offline comparison](../../../projects/eeg/lab/native_compare.py) from the checkout root inside the [pinned Halo evaluator image](../release/evidence/replay-protocol.json). Use the `inputs` directory from the [judge kit](JUDGE.md) for the corresponding panel as `KIT`. Set `ARCHIVE` to the directory containing the hosted `checklist-results.json` and `checklist-trajectories.jsonl`. Keep the [transport receipt](../../../projects/eeg/lab/native_transport.py) `run.json` alongside them when available. Choose a new output filename.

```bash
python -m projects.eeg.lab.native_compare "$KIT" "$ARCHIVE" /tmp/native-comparison.json \
  --panel synthetic --seed 1042
```

For each repeat, select its archive and change `--seed` to the Qwen seed in the table. For the [new wording](BLIND.md), use `--panel blind --seed 1042` and the blind inputs.

The command checks the cohort, requests, locked checklist and tool definitions. It verifies the local archives against the [original results](results/synthetic.json) or [wording results](results/blind.json) and the hosted file digests against the transport receipt if present. It rejects missing generations and disagreements between results and trajectories. It replays accepted tools, maps fresh receipt IDs to their archived counterparts, resubmits the recorded answer and checks the verifier's success, reward and reason. Rejected calls contribute to the error analysis. Exact replay of the recorded numerical outputs depends on the pinned environment. We observed last-digit differences on a Mac.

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

## What reached the provider?

Qwen used temperature 0.2 and top-p 0.95. For GPT-5.4, OpenRouter received the messages, tools, model name, a 1,024-token cap per turn, reasoning effort set to none and [routing constraints](../../../projects/eeg/lab/frontier.py) requiring zero data retention and denying data collection. **No seed, temperature or top-p went to OpenRouter.** The local evaluator's `requested_seed` in `run.json` and the sampling fields in its rollout metadata describe the local client. Each pass used an empty response cache. The client kept the assistant content and tool calls, replacing provider response IDs with local IDs.

The provider record identifies OpenAI and `openai/gpt-5.4`. The 960 billed turns matched all 960 reconstructed request hashes. OpenRouter reported $1.845672 for the three original passes and $0.680291 for the wording challenge, or $2.525963 in total. There is no independent attestation of hosted weights, sampling or serving engine. Matching counts on a small task do not establish statistical equivalence, a cost advantage or comparable performance on other EEG analyses.

## Verify what the client sent

Place each pass's `billing.jsonl` alongside its trajectories. This offline check reconstructs every provider request from the conversation before each assistant turn and compares the multiset of SHA-256 hashes against the client log. The hash covers the sorted JSON representation of the request body. It does not authenticate the provider.

```bash
python - "$ARCHIVE" <<'PYTHON'
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from projects.eeg.lab.frontier import payload

folder = Path(sys.argv[1])
meta, *rows = map(json.loads, (folder / "checklist-trajectories.jsonl").read_text().splitlines())
actual = Counter()
for row in rows:
    messages = row["messages"]
    for i, message in enumerate(messages):
        if message["role"] == "assistant":
            body = payload("openai/gpt-5.4", messages[:i]) | {"tools": meta["tools"], "max_tokens": 1024}
            actual[sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()] += 1
expected = Counter(r["body"] for r in map(json.loads, (folder / "billing.jsonl").read_text().splitlines()))
if actual != expected:
    raise ValueError("Request hashes differ")
print(actual.total(), "matched turns")
PYTHON
```
