"""Check a verified SFT export against the frozen development cohorts it must stay apart from.

Each exported training row is matched to its provenance entry and its source case in the collection. A row leaks
when it is a development task, shares a recording digest or an exact goal with one, names a development task id or
recording handle anywhere in its messages, or states its minimum in the held-out windows wording.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.evaluation.trajectory_audit import stated_minimum


def normalize_goal(goal: str) -> str:
    return " ".join(goal.lower().split())


def cohort_index(cohorts: dict[str, tuple[Path, Path]]) -> dict:
    """Task ids, recording digests, recording handles and normalized goals of every development case, by cohort."""
    index = {"task_id": {}, "digest": {}, "handle": {}, "goal": {}}
    for name, (public_root, dataset) in cohorts.items():
        for line in dataset.read_text().splitlines():
            case = load_public_case(public_root, json.loads(line)["task_id"])
            tag = f"{name}:{case.task_id}"
            index["task_id"].setdefault(case.task_id, []).append(tag)
            index["digest"].setdefault(case.input_digest, []).append(tag)
            index["handle"].setdefault(case.recording_handle, []).append(tag)
            index["goal"].setdefault(normalize_goal(case.goal), []).append(tag)
    return index


def _training_rows(export: Path) -> list[tuple[dict, dict]]:
    manifest = json.loads((export / "manifest.json").read_text())
    data = (export / "train.jsonl").read_bytes()
    if manifest["rows"]["train"]["sha256"] != sha256(data).hexdigest():
        raise ValueError("train.jsonl differs from the export manifest; audit the bytes the manifest names")
    rows = [json.loads(line) for line in data.splitlines()]
    provenance = [entry for entry in manifest["provenance"] if entry["split"] == "train"]
    if len(rows) != len(provenance):
        raise ValueError(f"{len(rows)} training rows but {len(provenance)} training provenance entries")
    return list(zip(rows, provenance, strict=True))


def audit_export(export: Path, collection_root: Path, cohorts: dict[str, tuple[Path, Path]]) -> dict:
    """Per-row leakage findings and their counts for one export."""
    index = cohort_index(cohorts)
    public_root = collection_root / "public"
    findings, counts, wordings = [], Counter(), Counter()
    rows = _training_rows(export)
    for row, entry in rows:
        case = load_public_case(public_root, entry["task_id"])
        text = json.dumps(row["messages"])
        try:
            wording = stated_minimum(case.goal)[0]
        except ValueError:
            wording = "unparsed"
        wordings[wording] += 1
        checks = {
            "development_task": index["task_id"].get(case.task_id, []),
            "shared_recording": index["digest"].get(case.input_digest, []),
            "shared_goal": index["goal"].get(normalize_goal(case.goal), []),
            "names_development_id": sorted(
                {
                    tag
                    for key in ("task_id", "handle")
                    for value, tags in index[key].items()
                    if value in text
                    for tag in tags
                }
            ),
            "held_out_wording": ["windows"] if wording == "windows" else [],
            "goal_missing_from_prompt": [] if case.goal in text else [case.task_id],
        }
        hits = {name: tags for name, tags in checks.items() if tags}
        counts.update(hits.keys())
        if hits:
            findings.append({"task_id": case.task_id, "lineage_id": entry["lineage_id"], **hits})
    return {
        "rows": len(rows),
        "wording": dict(sorted(wordings.items())),
        "cohorts": {
            name: len({t for tags in index["task_id"].values() for t in tags if t.startswith(f"{name}:")})
            for name in cohorts
        },
        "counts": dict(sorted(counts.items())),
        "findings": findings,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", required=True, type=Path, help="Directory holding manifest.json and train.jsonl")
    parser.add_argument("--collection-root", required=True, type=Path, help="Collection the export was drawn from")
    parser.add_argument(
        "--cohort",
        required=True,
        nargs=3,
        action="append",
        metavar=("NAME", "PUBLIC_ROOT", "DATASET"),
        help="A frozen development cohort: its name, public cases and development.jsonl",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit_export(args.export, args.collection_root, {n: (Path(p), Path(d)) for n, p, d in args.cohort})
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
