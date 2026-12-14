"""Synthetic-only, single-response provider control, separate from the seeded local model comparison."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from projects.eeg.lab import holdout, panels, plan_control, task

MODELS = {
    "anthropic/claude-sonnet-4.6": {"temperature": 0.2},
    "openai/gpt-5.4": {"reasoning": {"effort": "none"}},
}


def payload(model, messages):
    return {
        "model": model,
        "messages": messages,
        "max_tokens": 512,
        "provider": {
            "zdr": True,
            "data_collection": "deny",
            "allow_fallbacks": False,
            "require_parameters": True,
            "max_price": {"prompt": 3, "completion": 15},
        },
        **MODELS[model],
    }


def inputs(root: Path):
    for name in ("unseen", "synthetic", "blind"):
        items = holdout.cases(672041) if name == "unseen" else plan_control.cases(root / name / "pilot")
        if panels.digest(items) != panels.DIGESTS[name]:
            raise ValueError("Unrecognized synthetic material")
        for variant, case, messages in panels.requests_for(name, items):
            if variant in ("table", "plan"):
                yield name, case, messages


def score(root, archive):
    counts = defaultdict(Counter)
    paired = defaultdict(list)
    records = list(map(json.loads, archive.read_bytes().splitlines()))
    model = records[0]["model"]
    expected = list(inputs(root))
    for (name, case, prompt), row in zip(expected, records, strict=True):
        if (
            row["id"] != case["id"]
            or row["panel"] != name
            or row["model"] != model
            or row["request"] != task.fingerprint(payload(model, prompt))
        ):
            raise ValueError("Mismatched frontier request")
        metrics = (task.grade if name == "unseen" else plan_control.grade)(case, row["text"])
        counts[name].update(metrics)
        counts[name].update(requests=1, truncated=row["finish"] == "length")
        paired[name, case["pair"]].append(metrics["solve"])
    for (name, _), pair in paired.items():
        if len(pair) != 2:
            raise ValueError("Broken pairing")
        counts[name].update(pairs=1, complete=all(pair))
    return dict(counts)
