"""Compare the served and scripted controllers on identical frozen EEG tasks."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from projects.eeg.halo.native_artifacts import verify_native_artifacts

_OUTCOMES = {
    (True, False): "base_only",
    (False, True): "scripted_only",
    (True, True): "both_solved",
    (False, False): "neither_solved",
}


def _index(rows, key):
    indexed = {row[key]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"duplicate {key} in pilot inputs")
    return indexed


def _base_failure(sample):
    trajectory = sample.get("trajectory") or {}
    info = trajectory.get("info") or {}
    if trajectory.get("truncated"):
        if info.get("eeg_tool_attempts", 0) >= 8:
            return "tool_budget"
        if info.get("output_budget_exhausted"):
            return "token_budget"
        return "truncated"
    return info.get("eeg_grade_reason", "unclassified")


def compare_pilot(freeze: dict, scripted: dict, base: list[dict]) -> dict:
    """Require the same frozen task set and report paired verdicts without hiding infrastructure losses."""
    if freeze["dataset_sha256"] != scripted["dataset_sha256"]:
        raise ValueError("scripted results use a different frozen dataset")
    if freeze.get("contract_version", "v0") != scripted.get("contract_version", "v0"):
        raise ValueError("scripted results use a different spectral contract")
    frozen = _index(freeze["inputs"], "task_id")
    scripted_by_id = _index(scripted["results"], "task_id")
    base_by_id = _index(base, "id")
    if not frozen or len(frozen) != freeze["cases"] or not frozen.keys() == scripted_by_id.keys() == base_by_id.keys():
        raise ValueError("frozen, scripted, and served result task sets must match exactly")

    outcomes = dict.fromkeys(_OUTCOMES.values(), 0)
    failures, infrastructure, rows = Counter(), Counter(), []
    for task_id, expected in frozen.items():
        control = scripted_by_id[task_id]
        if control["input_digest"] != expected["signal_sha256"]:
            raise ValueError(f"scripted signal differs from frozen input for {task_id}")
        samples = base_by_id[task_id]["samples"]
        if len(samples) != 1:
            raise ValueError("paired pilot expects one served sample per task")
        sample = samples[0]
        base_success = sample.get("success")
        script_success = control["success"]
        if type(script_success) is not bool:
            raise ValueError("scripted success must be Boolean")
        if "generation_error" in sample:
            reason = "generation_error"
            infrastructure[reason] += 1
            base_success = None
        elif "error" in sample:
            reason = "invalid_episode"
            infrastructure[reason] += 1
            base_success = None
        elif type(base_success) is not bool:
            raise ValueError("served verdict must be Boolean or carry an infrastructure error")
        else:
            outcomes[_OUTCOMES[base_success, script_success]] += 1
            reason = "accepted" if base_success else _base_failure(sample)
            if not base_success:
                failures[reason] += 1
        rows.append(
            {
                "task_id": task_id,
                "base_success": base_success,
                "base_reason": reason,
                "scripted_success": script_success,
                "scripted_reason": control["reason"],
            }
        )
    scored = sum(outcomes.values())
    return {
        "dataset_sha256": freeze["dataset_sha256"],
        "attempted_pairs": len(rows),
        "scored_pairs": scored,
        "outcomes": outcomes,
        "base_success_rate_on_scored_pairs": (outcomes["both_solved"] + outcomes["base_only"]) / scored
        if scored
        else None,
        "scripted_success_rate_on_scored_pairs": (outcomes["both_solved"] + outcomes["scripted_only"]) / scored
        if scored
        else None,
        "base_generation_errors": infrastructure["generation_error"],
        "base_invalid_episodes": infrastructure["invalid_episode"],
        "base_failures": dict(failures),
        "results": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--scripted", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--trajectories", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inputs = {
        key: getattr(args, key).read_bytes() for key in ("freeze", "scripted", "base", "dataset", "trajectories")
    }
    freeze, scripted, base = (json.loads(inputs[key]) for key in ("freeze", "scripted", "base"))
    native = verify_native_artifacts(freeze, inputs["dataset"], base, inputs["trajectories"])
    summary = compare_pilot(freeze, scripted, base)
    summary["native_artifacts"] = native
    summary["report_inputs_sha256"] = {key: hashlib.sha256(data).hexdigest() for key, data in inputs.items()}
    with args.output.open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
