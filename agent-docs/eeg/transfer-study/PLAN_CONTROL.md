# One-response planning control

Can the model recover the requested plan before seeing EEG measurements? Send each model the same [two messages](../../../projects/eeg/lab/plan_control.py) in a fresh conversation. The user message contains the original goal and public event map. The system message defines the six plan fields, supported values and defaults from the [spectral contract](../science.md). No examples, tools, signal data, plan references, retries or format repairs enter the conversation.

The response must normalize the required count itself. Twenty clean seconds mean ten two-second windows. Twenty clean windows stay twenty. The tool-based workflow accepts the original amount and unit and converts them in software. This control tests a different interface, so its plan accuracy and the tool workflow's end-to-end success rate answer different questions.

## Inputs

From the repository root, set `STUDY` to the extracted input directory containing `cohorts`. The following check hashes the complete local records, including the private answers. Only send `item["messages"]` for inference.

```bash
python - "$STUDY" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
from projects.eeg.lab.plan_control import cases

for panel in ("synthetic", "blind"):
    items = cases(Path(sys.argv[1]) / "cohorts" / panel / "pilot")
    data = b"".join(
        (json.dumps(item, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()
        for item in items
    )
    print(panel, len(items), hashlib.sha256(data).hexdigest())
PY
```

| Panel | Requests | SHA-256 |
| --- | ---: | --- |
| synthetic | 48 | `945350a40ef0c266d2d2a99d506ed5c3404a270613db47a7f2626c684b857a8c` |
| blind | 48 | `ab386eefab6c04df225e44e5c2974eef977b6bfef6a44ab3a28aac21362492d8` |

The system text has SHA-256 `8b039866529356e5ea802234e0665661ee8eb5d3067eb91165677625633cae9e`. Both panels reuse earlier evaluation items. The control isolates a new interface on familiar evaluation material. Reserve new claims about generalization for fresh data.

## Scoring

Call `grade(item, text)` on the raw assistant text. A single object with unique keys earns `parse`. Exact keys, allowed values and strict types earn `schema`. The direction metric checks the order of condition labels, independent of the eventual EEG effect. The other field metrics check the region, normalized count, flag choice, event map and protocol. A malformed response still counts in the denominator. A correct field in an otherwise incomplete object earns credit for that field only. A solve requires the entire schema and the exact reference plan.

Count a pair as solved only when both requests with the same recording digest pass at the same sampling seed. Each panel contains eight pairs that reverse condition order, eight that change minimum count and eight that keep the same normalized plan. Report these groups separately to distinguish sensitivity to a change from consistency under equivalent wording. No pair isolates a region or flag change.
