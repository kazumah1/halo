"""Verify the sealed evaluation against the exact SFT export used by the candidate."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

from projects.eeg.contracts.loading import load_public_case, load_signal
from projects.eeg.evaluation.export_isolation import audit_export
from projects.eeg.generation.cases import build_signal_fingerprint
from projects.eeg.halo.freeze import verify_frozen_split


def read_comparison_protocol(path: Path, digest: str) -> dict:
    """Read the exact preregistered protocol and check its three repetitions."""
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError("Comparison protocol SHA-256 differs from the recorded freeze")
    plan = json.loads(payload)
    for key in ("training_seed", "sampling_seed"):
        seeds = [rep[key] for rep in plan["repetitions"]]
        if len(seeds) != 3 or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != 3:
            raise ValueError(f"Three distinct nonnegative {key} values are required")
    return plan


def read_isolation_receipt(path: Path, digest: str, cohort: dict) -> dict:
    """Verify a clean isolation receipt for the exact evaluator dataset."""
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError("Sealed isolation receipt differs from the locked digest")
    receipt = json.loads(payload)
    if (
        receipt["eligible"] is not True
        or receipt["counts"]
        or receipt["sealed_cases_with_shared_goal"] != 0
        or receipt["training_rows"] < 1
        or (receipt["cohort_freeze_sha256"], receipt["cohort_dataset_sha256"], receipt["sealed_cases"])
        != (cohort["freeze_sha256"], cohort["dataset_sha256"], cohort["cases"])
    ):
        raise ValueError("Sealed isolation receipt did not clear this exact cohort")
    return receipt


def verify_sealed_source(sealed_collection: Path, frozen: Path) -> tuple[dict, dict]:
    """Check the exact source and freeze before auditing the spectral blind split."""
    freeze = verify_frozen_split(sealed_collection, frozen, split="blind_test")
    if freeze.get("contract_version") != "v4":
        raise ValueError("The sealed spectral comparison expects the v4 freeze")
    return freeze, json.loads((sealed_collection / "private/manifest.json").read_bytes())


def _fingerprint(public: Path, row: dict) -> str:
    case = load_public_case(public, row["task_id"])
    if case.input_digest != row["input_digest"]:
        raise ValueError("Recording digest differs from collection provenance")
    return build_signal_fingerprint(load_signal(public, case))


def audit_sealed_isolation(
    export: Path,
    training_collection: Path,
    preflight: Path,
    preflight_sha256: str,
    sealed_collection: Path,
    frozen: Path,
) -> dict:
    """Return a shareable aggregate receipt while keeping both collections local."""
    preflight_bytes = preflight.read_bytes()
    if sha256(preflight_bytes).hexdigest() != preflight_sha256:
        raise ValueError("SFT preflight differs from the checkpoint's recorded preflight")
    export_bytes = (export / "manifest.json").read_bytes()
    export_sha256 = sha256(export_bytes).hexdigest()
    if json.loads(preflight_bytes)["export_manifest_sha256"] != export_sha256:
        raise ValueError("Export differs from the data used for SFT preflight")
    export_manifest = json.loads(export_bytes)
    training_bytes = (training_collection / "private/manifest.json").read_bytes()
    if sha256(training_bytes).hexdigest() != export_manifest["collection_manifest_sha256"]:
        raise ValueError("Training collection differs from the verified export source")
    training = json.loads(training_bytes)
    if training["include_blind"] or training["audit_findings"]:
        raise ValueError("Training export must come from an audited non-blind collection")
    training_by_id = {task["task_id"]: task for task in training["tasks"] if task["split"] == "train"}
    training_rows = []
    for entry in export_manifest["provenance"]:
        row = training_by_id.get(entry["task_id"])
        if entry["split"] != "train" or row is None or row["lineage_id"] != entry["lineage_id"]:
            raise ValueError("SFT export provenance differs from the training split or lineage")
        training_rows.append(row)
    if not training_rows or len({row["task_id"] for row in training_rows}) != len(training_rows):
        raise ValueError("Expected a nonempty export with distinct training tasks")

    freeze, sealed_manifest = verify_sealed_source(sealed_collection, frozen)
    sealed_rows = [task for task in sealed_manifest["tasks"] if task["split"] == "blind_test"]
    sealed_public = sealed_collection / "public"
    report = audit_export(export, training_collection, {"sealed": (sealed_public, frozen / "blind_test.jsonl")})
    counts = report["counts"]
    for key, label in (("lineage_id", "shared_lineage"), ("seed", "shared_seed")):
        held_out = {row[key] for row in sealed_rows}
        if count := sum(row[key] in held_out for row in training_rows):
            counts[label] = count
    sealed_fingerprints = {_fingerprint(sealed_public, row) for row in sealed_rows}
    training_public = training_collection / "public"
    if count := sum(_fingerprint(training_public, row) in sealed_fingerprints for row in training_rows):
        counts["shared_signal_fingerprint"] = count
    return {
        "eligible": not counts,
        "training_rows": report["rows"],
        "sealed_cases": freeze["cases"],
        "counts": counts,
        "sealed_cases_with_shared_goal": len(
            {tag for finding in report["findings"] for tag in finding.get("shared_goal", [])}
        ),
        "cohort_freeze_sha256": sha256((frozen / "freeze.json").read_bytes()).hexdigest(),
        "cohort_dataset_sha256": freeze["dataset_sha256"],
        "training_collection_config_sha256": training.get("config_sha256"),
        "sealed_collection_config_sha256": sealed_manifest.get("config_sha256"),
        "export_manifest_sha256": export_sha256,
        "sft_preflight_sha256": preflight_sha256,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", required=True, type=Path)
    parser.add_argument("--training-collection", required=True, type=Path)
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--preflight-sha256", required=True)
    parser.add_argument("--sealed-collection", required=True, type=Path)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit_sealed_isolation(
        args.export,
        args.training_collection,
        args.preflight,
        args.preflight_sha256,
        args.sealed_collection,
        args.frozen,
    )
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    with args.output.open("x") as stream:
        stream.write(payload)
    sys.stdout.write(payload)
    raise SystemExit(0 if report["eligible"] else 1)


if __name__ == "__main__":
    main()
