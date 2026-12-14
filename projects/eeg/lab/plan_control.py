"""One-response planning control for fixed alpha requests. No EEG samples or tool calls."""

import json
import re
from collections import Counter
from pathlib import Path

from projects.eeg.evaluation.wording_overlap import checked
from projects.eeg.lab.task import unique_object

SYSTEM = """Translate an analyst's request into a spectral EEG analysis plan. Return one JSON object only, with exactly these six fields.
- "protocol_id" is "alpha_welch_v0".
- "roi_profile" is "posterior4" for O1, O2, P3 and P4 (default) or "occipital2" for O1 and O2 alone.
- "contrast" is an ordered array containing "eyes_open" and "eyes_closed" once each. The signed contrast is 10 log10(first power / second power). Put the comparison condition first and its reference or baseline second. The default is eyes closed relative to eyes open.
- "condition_map" is the supplied event-code to condition-label object. Copy its keys and values unchanged.
- "minimum_count" is the required integer number of clean windows per condition, either 10 (default) or 20. One window lasts two seconds. Divide a duration in seconds by two. Keep a count of windows unchanged, even if the request also specifies their duration.
- "apply_supplied_flags" is a boolean. Use true to honor the supplied bad-channel and bad-span flags (default), or false to disregard them. Automatic quality checks still apply.
Use only the request and the supplied map. Do not compute power or give a measurement."""


def _messages(goal, mapping):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Event map: {json.dumps(mapping, sort_keys=True)}\nRequest: {goal}"},
    ]


def _valid_plan(plan: dict) -> bool:
    codes = plan.get("condition_map")
    levels = ("eyes_open", "eyes_closed")
    return (
        set(plan)
        == {"protocol_id", "roi_profile", "contrast", "condition_map", "minimum_count", "apply_supplied_flags"}
        and plan["protocol_id"] == "alpha_welch_v0"
        and plan["roi_profile"] in ("posterior4", "occipital2")
        and plan["contrast"] in (list(levels), list(reversed(levels)))
        and isinstance(codes, dict)
        and len(codes) == 2
        and all(label in codes.values() for label in levels)
        and type(plan["minimum_count"]) is int
        and plan["minimum_count"] in (10, 20)
        and type(plan["apply_supplied_flags"]) is bool
    )


def cases(root: Path) -> list[dict]:
    """Load a frozen pilot. Only messages are model inputs. Pair by the shared recording digest."""
    trusted = root / "trusted"
    freeze = json.loads((trusted / "freeze.json").read_bytes())
    rows = checked(trusted / "development.jsonl", freeze["dataset_sha256"])
    inputs = {item["task_id"]: item for item in freeze["inputs"]}
    if len(inputs) != len(freeze["inputs"]) or len(inputs) != 48 or freeze["contract_version"] != "v4":
        raise ValueError("Expected 48 distinct tasks from a v4 spectral pilot")
    panel = []
    for row in map(json.loads, rows.splitlines()):
        task = row["task_id"]
        if not re.fullmatch(r"t-[0-9a-f]{24}", task) or task not in inputs:
            raise ValueError("Missing, duplicate or unknown task")
        item = inputs.pop(task)
        public = json.loads(checked(root / "public" / task / "case.json", item["case_sha256"]))
        ref = json.loads(row["verifier_spec"])
        if not (
            ref["task_id"] == public["task_id"] == task
            and ref["input_digest"] == public["input_digest"] == item["signal_sha256"]
            and row["prompt"] == public["goal"]
            and public["family"] == "alpha_compare"
            and _valid_plan(ref["required_plan"])
            and ref["required_plan"]["condition_map"] == public["condition_map"]
        ):
            raise ValueError("Inconsistent public request and trusted reference")
        panel.append(
            {
                "id": task,
                "pair": public["input_digest"],
                "messages": _messages(public["goal"], public["condition_map"]),
                "answer": ref["required_plan"],
            }
        )
    if inputs or set(Counter(case["pair"] for case in panel).values()) != {2}:
        raise ValueError("Expected two requests on each of 24 recordings")
    return sorted(panel, key=lambda case: (case["pair"], case["id"]))


def grade(case: dict, text: str) -> dict[str, bool]:
    """Require an exact, schema-valid plan. Also score each field independently on parsed objects."""
    answer = case["answer"]
    metrics = dict.fromkeys(
        ("parse", "schema", "roi", "direction", "minimum", "flags", "mapping", "protocol", "solve"), False
    )
    try:
        obj = json.loads(text, object_pairs_hook=unique_object)
    except (ValueError, RecursionError, TypeError):
        return metrics
    if not isinstance(obj, dict):
        return metrics
    metrics["parse"] = True
    metrics["schema"] = _valid_plan(obj)
    metrics["roi"] = obj.get("roi_profile") == answer["roi_profile"]
    metrics["direction"] = obj.get("contrast") == answer["contrast"]
    metrics["minimum"] = type(obj.get("minimum_count")) is int and obj["minimum_count"] == answer["minimum_count"]
    metrics["flags"] = obj.get("apply_supplied_flags") is answer["apply_supplied_flags"]
    metrics["mapping"] = obj.get("condition_map") == answer["condition_map"]
    metrics["protocol"] = obj.get("protocol_id") == answer["protocol_id"]
    metrics["solve"] = metrics["schema"] and obj == answer
    return metrics
