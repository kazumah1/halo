"""Run the analytical EEG demonstration through the spectral grader."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import VerifierSpec
from projects.eeg.halo.scripted import evaluate_scripted
from projects.eeg.halo.smoke_inputs import build_smoke_inputs


def run_demo(root: Path) -> dict:
    """Show the same recording with a reversed contrast and a stricter evidence minimum."""
    build_smoke_inputs(root)
    public = root / "public"
    dataset = root / "trusted/smoke.jsonl"
    forward, reverse = [json.loads(line) for line in dataset.read_bytes().splitlines()]
    task_id = "alpha_stricter_minimum"
    case = load_public_case(public, forward["task_id"])
    stricter_case = case.model_copy(
        update={
            "task_id": task_id,
            "recording_handle": f"rec-{task_id}",
            "goal": case.goal + " Require 40 clean seconds per condition.",
        }
    )
    (public / task_id).mkdir()
    copyfile(public / case.task_id / "signal.npy", public / task_id / "signal.npy")
    (public / task_id / "case.json").write_text(stricter_case.model_dump_json(indent=2) + "\n")

    verifier = VerifierSpec.model_validate_json(forward["verifier_spec"])
    stricter_plan = verifier.required_plan.model_copy(update={"minimum_count": 20})
    stricter_verifier = verifier.model_copy(update={"task_id": task_id, "required_plan": stricter_plan})
    demo_dataset = root / "trusted/demo.jsonl"
    demo_dataset.write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in (
                forward,
                reverse,
                {
                    "task_id": task_id,
                    "prompt": stricter_case.goal,
                    "verifier_spec": stricter_verifier.model_dump_json(),
                },
            )
        )
    )

    results = evaluate_scripted(public, demo_dataset, contract_version="v4")
    if results["solved"] != results["cases"]:
        raise ValueError("The analytical fixture demo did not receive the expected grades")
    report = {
        "controller": "scripted analytical fixture",
        "contract": "spectral v4",
        "cases": [
            {
                "goal": load_public_case(public, result["task_id"]).goal,
                "recorded_result": {
                    key: value
                    for key, value in result["submission"].items()
                    if key not in {"receipt_id", "plan_id", "task_id"}
                },
                "grade": result["reason"],
            }
            for result in results["results"]
        ],
    }
    (root / "demo.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    run_demo(args.output_dir)
