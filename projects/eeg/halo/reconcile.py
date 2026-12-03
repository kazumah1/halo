"""Offline reconciliation of reference, public tool math, and trusted replay."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from projects.eeg.contracts.loading import load_public_case, load_signal
from projects.eeg.contracts.records import VerifierSpec
from projects.eeg.environment.analysis import inspect_alpha_qc, inspect_erp_qc, measure_alpha, measure_erp
from projects.eeg.grading.replay import replay_alpha, replay_erp
from projects.eeg.reference.adapter import reference_evidence, reference_result

_REGISTRY = Path(__file__).parents[1] / "contracts" / "protocols.json"


def reconcile_case(root, case, verifier):
    """List any disagreement on saved bytes; use stricter tolerances than scoring."""
    if (verifier.task_id, verifier.input_digest, verifier.registry_version) != (
        case.task_id,
        case.input_digest,
        case.registry_version,
    ):
        raise ValueError("verifier identity mismatch")
    plan = verifier.required_plan
    erp = case.family == "erp_mean_contrast"
    inspect = inspect_erp_qc if erp else inspect_alpha_qc
    measure = measure_erp if erp else measure_alpha
    replay_signal = replay_erp if erp else replay_alpha
    signal = load_signal(root, case)
    reference = reference_result(case, signal, plan)
    expected, expected_values = reference_evidence(case, signal, plan, "reconcile", "reconcile")
    replay, replay_values = replay_signal(root, case, plan, "reconcile", "reconcile")
    protocol = json.loads(_REGISTRY.read_bytes())[plan.protocol_id]
    channels, minimum = protocol["roi_profiles"][plan.roi_profile]
    eligible, excluded, reason = inspect(case, signal, channels, minimum, plan.apply_supplied_flags)
    measured_conditions, measured_values = {}, {}
    if reason is None:
        measured_conditions, measured_values, reason = measure(case, plan, signal, eligible, protocol)
    errors = []
    for engine, observed_reason, included, rejected, per_condition, values in (
        ("tool", reason, eligible, excluded, measured_conditions, measured_values),
        (
            "grader",
            replay.abstention_reason,
            replay.eligible_channels,
            replay.excluded_channels,
            replay.conditions,
            replay_values,
        ),
    ):
        if observed_reason != expected.abstention_reason:
            errors.append(f"{engine}:abstention")
        if included != expected.eligible_channels or rejected != expected.excluded_channels:
            errors.append(f"{engine}:channel_selection")
        if per_condition != expected.conditions:
            errors.append(f"{engine}:{'trial_selection' if erp else 'window_selection'}")
        if values.keys() != expected_values.keys() or any(
            not math.isclose(values[key], estimated, rel_tol=0.0 if erp else 1e-9, abs_tol=1e-9 if erp else 0.0)
            for key, estimated in expected_values.items()
        ):
            errors.append(f"{engine}:{'condition_mean' if erp else 'condition_power'}")
        if values.keys() == expected_values.keys() and values:
            first, second = plan.contrast
            contrast = values[first] - values[second] if erp else 10 * math.log10(values[first] / values[second])
            if not math.isclose(contrast, reference["contrast_value"], abs_tol=1e-9, rel_tol=0.0):
                errors.append(f"{engine}:contrast")
    return errors


def reconcile_dataset(root: Path, dataset: Path) -> dict:
    """Reconcile every ordered row and fingerprint the dataset and public manifests."""
    source = dataset.read_bytes()
    rows = []
    seen = set()
    for line in source.splitlines():
        row = json.loads(line)
        task_id = row["task_id"]
        if task_id in seen:
            raise ValueError("dataset contains duplicate task IDs")
        seen.add(task_id)
        case = load_public_case(root, task_id)
        if row["prompt"] != case.goal:
            raise ValueError("dataset prompt differs from the public case goal")
        verifier = VerifierSpec.model_validate_json(row["verifier_spec"])
        rows.append(
            {
                "task_id": case.task_id,
                "signal_sha256": case.input_digest,
                "case_sha256": hashlib.sha256((root / task_id / "case.json").read_bytes()).hexdigest(),
                "disagreements": reconcile_case(root, case, verifier),
            }
        )
    if not rows:
        raise ValueError("dataset has no cases")
    return {
        "dataset_sha256": hashlib.sha256(source).hexdigest(),
        "cases": len(rows),
        "agreed": sum(not row["disagreements"] for row in rows),
        "results": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = reconcile_dataset(args.public_root, args.dataset)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    raise SystemExit(0 if report["cases"] == report["agreed"] else 1)
