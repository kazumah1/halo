"""Report post hoc sensitivity to similar goal wording, without revealing individual cases."""

import argparse
import json
import sys
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path


def checked(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Digest mismatch for {path.name}")
    return raw


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def audit(export: Path, dataset: Path, archives: Path, report: dict) -> dict:
    manifest = checked(export / "manifest.json", "f910f29c4876f644a965788a09681ba923153e733d99620a5656008b1bc405c2")
    rows = checked(export / "train.jsonl", json.loads(manifest)["rows"]["train"]["sha256"])
    goals = []
    for line in rows.splitlines():
        user = json.loads(line)["messages"][1]
        goal, sep, handle = user["content"].rpartition("\nRecording handle: ")
        if user["role"] != "user" or not sep or not handle or not goal:
            raise ValueError("Unexpected demonstration format")
        goals.append(normalize(goal))
    encoded = checked(dataset, report["cohort"]["dataset_sha256"])
    similarities = {}
    for item in map(json.loads, encoded.splitlines()):
        request = normalize(item["prompt"])
        similarities[item["task_id"]] = max(SequenceMatcher(None, g, request, autojunk=False).ratio() for g in goals)
    if len(similarities) != report["cohort"]["cases"] or len(report["repetitions"]) != 3:
        raise ValueError("Incomplete evaluation")
    episodes = {"base": [], "trained": []}
    for rep in report["repetitions"]:
        for arm, pooled in episodes.items():
            path = archives / f"rep-{rep['training_seed']}" / f"{arm}-trajectories.jsonl"
            raw = checked(path, rep["archive_sha256"][arm]["trajectories_sha256"])
            cases = [json.loads(line) for line in raw.splitlines()[1:]]
            if len(cases) != len(similarities) or {case["id"] for case in cases} != similarities.keys():
                raise ValueError("Archive membership differs from evaluation data")
            for case in cases:
                success = case["success"]
                if type(success) is not bool:
                    raise ValueError("Missing binary grade")
                pooled.append(
                    (similarities[case["id"]], success, success and not case["info"].get("eeg_submission_nudged"))
                )
    results = []
    for threshold in (0.8, 0.9, 0.95, 0.99, 1.0):
        retained = sum(score < threshold for score in similarities.values())
        row = {"exclude_at_or_above": threshold, "cases_retained": retained, "episodes_per_arm": 3 * retained}
        for arm, pooled in episodes.items():
            row[arm] = {
                "success": sum(ok for score, ok, _ in pooled if score < threshold),
                "without_reminder": sum(direct for score, _, direct in pooled if score < threshold),
            }
        results.append(row)
    return {"export_rows": len(goals), "evaluation_cases": len(similarities), "sensitivity": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("export", "dataset", "archives", "report"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    output = audit(args.export, args.dataset, args.archives, json.loads(args.report.read_bytes()))
    sys.stdout.write(json.dumps(output, indent=2) + "\n")
