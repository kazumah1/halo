"""Check the locked teacher selection for goal overlap before spending credits."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.evaluation.export_isolation import normalize_goal
from projects.eeg.halo.sealed_isolation import verify_sealed_source
from projects.eeg.halo.teacher_pilot import validate_selection


def audit_selection_goals(
    training_collection: Path,
    selection_path: Path,
    selection_sha256: str,
    sealed_collection: Path,
    frozen: Path,
) -> dict:
    """Return counts and provenance digests without exposing sealed goals or task IDs."""
    selection = validate_selection(training_collection, selection_path, selection_sha256)
    freeze, sealed_manifest = verify_sealed_source(sealed_collection, frozen)
    training_manifest = json.loads((training_collection / "private/manifest.json").read_bytes())
    selected_goals = {
        normalize_goal(load_public_case(training_collection / "public", task["task_id"]).goal)
        for task in selection["tasks"]
    }
    collisions = sum(
        normalize_goal(load_public_case(sealed_collection / "public", task["task_id"]).goal) in selected_goals
        for task in sealed_manifest["tasks"]
        if task["split"] == "blind_test"
    )
    return {
        "selected_tasks": len(selection["tasks"]),
        "sealed_cases": freeze["cases"],
        "sealed_cases_with_shared_goal": collisions,
        "teacher_selection_sha256": selection_sha256,
        "cohort_freeze_sha256": sha256((frozen / "freeze.json").read_bytes()).hexdigest(),
        "cohort_dataset_sha256": freeze["dataset_sha256"],
        "training_collection_config_sha256": training_manifest.get("config_sha256"),
        "sealed_collection_config_sha256": sealed_manifest.get("config_sha256"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-collection", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--sealed-collection", required=True, type=Path)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit_selection_goals(
        args.training_collection, args.selection, args.selection_sha256, args.sealed_collection, args.frozen
    )
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    with args.output.open("x") as stream:
        stream.write(payload)
    sys.stdout.write(payload)
    raise SystemExit(1 if report["sealed_cases_with_shared_goal"] else 0)


if __name__ == "__main__":
    main()
