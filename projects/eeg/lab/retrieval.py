"""Match public goals to committed training plans by word-count cosine similarity."""

import argparse
import json
import re
import sys
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import batched
from pathlib import Path

import pyarrow as pa

from projects.eeg.contracts.records import SpectralPlanRequest
from projects.eeg.evaluation.wording_overlap import checked
from projects.eeg.lab.plan_control import cases, grade

_MANIFEST = "09a0053d07694c2d702fb9fc5b662181157467cf43057f3f310d2b4829858ed9"
_TRAIN = "a2582ec234e702b3997ea66243387c287e3d26424bae1e16519d7b99c10ebffb"


def _counts(goal):
    words = re.findall("[a-z0-9]+", goal.casefold())
    terms = Counter((word,) for word in words)
    terms.update(zip(words, words[1:], strict=False))
    if not terms:
        raise ValueError("A goal needs at least one word")
    return terms


def build_index(records, manifest):
    """Verify provenance for training records and index only complete plan calls, in training order."""
    provenance = {p["task_id"]: p for p in manifest["provenance"] if p["split"] == "train"}
    index = []
    for messages in records:
        inspection = next(m for m in messages if m.get("name") == "inspect_recording" and m["role"] == "tool")
        source = json.loads(inspection["content"])
        task = source["task_id"]
        entry = provenance.pop(task, None)
        if entry is None or (entry["goal"], entry["input_digest"]) != (source["goal"], source["input_digest"]):
            raise ValueError("Training task missing, duplicated or mismatched")
        calls = [x["function"] for m in messages if m["role"] == "assistant" for x in m.get("tool_calls", [])]
        commits = [json.loads(call["arguments"])["plan"] for call in calls if call["name"] == "commit_plan"]
        if not commits:
            continue
        (plan,) = commits
        answer = SpectralPlanRequest.model_validate(plan).analysis_plan().model_dump(exclude={"condition_map"})
        terms = _counts(source["goal"])
        index.append((task, terms, sum(n * n for n in terms.values()), answer))
    if not index:
        raise ValueError("No complete training plans")
    return index


def load_index(root: Path):
    """Read only the actual training shard, excluding the validation split in the source export."""
    manifest = json.loads(checked(root / "export" / "manifest.json", _MANIFEST))
    train = checked(root / "ready/dataset/train/data-00000-of-00001.arrow", _TRAIN)
    messages = pa.ipc.open_stream(train).read_all().column("messages")
    return build_index(map(json.loads, messages.to_pylist()), manifest)


def predict(index, messages):
    """Return the closest training ID and its plan with the supplied event map."""
    metadata, separator, goal = messages[1]["content"].partition("\nRequest: ")
    if not separator or not metadata.startswith("Event map: "):
        raise ValueError("Expected the plan control's event map and request")
    mapping = json.loads(metadata.removeprefix("Event map: "))
    query = _counts(goal)

    def score(item):
        _, terms, norm, _ = item
        # The squared query norm is constant across neighbors. Rational comparison preserves exact ties.
        dot = sum(n * terms[t] for t, n in query.items())
        return Fraction(dot * dot, norm)

    task, _, _, answer = max(index, key=score)
    return task, answer | {"condition_map": mapping}


def evaluate(index, pilot: Path):
    """Choose all neighbors from messages alone, then grade the predictions."""
    panel = cases(pilot)
    predictions = [predict(index, item["messages"]) for item in panel]
    grades = [grade(item, json.dumps(plan)) for item, (_, plan) in zip(panel, predictions, strict=True)]
    transcript = [(item["id"], task, plan) for item, (task, plan) in zip(panel, predictions, strict=True)]
    return {
        "requests": len(panel),
        "pairs": len(panel) // 2,
        "solved_pairs": sum(a["solve"] and b["solve"] for a, b in batched(grades, 2)),
        "correct": {k: sum(row[k] for row in grades) for k in grades[0]},
        "prediction_sha256": sha256(json.dumps(transcript, sort_keys=True).encode()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("pilot", type=Path, nargs="+")
    args = parser.parse_args()
    bank = load_index(args.study)
    sys.stdout.write(
        json.dumps({"candidates": len(bank), "panels": [evaluate(bank, p) for p in args.pilot]}, indent=2) + "\n"
    )
