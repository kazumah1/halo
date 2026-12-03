"""Reconcile the v4 literal-minimum contract against this branch's reference on frozen cases.

A scripted policy commits the required plan with one literal reading of the goal's minimum and copies the tool
outputs into its submission. Production runs the episode and grades it; the reference predicts the outcome from the
goal alone, and the trajectory audit reads the transcript back. Any disagreement among the three is reported.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import VerifierSpec
from projects.eeg.evaluation.local_base import run_episode
from projects.eeg.evaluation.trajectory_audit import (
    episode_record,
    literal_reading,
    literal_window_count,
    stated_minimum,
)

READINGS = ("as_stated", "same_windows", "unit_swapped", "amount_changed")
CONTRACT = "v4"


def reading_literal(goal: str, reading: str) -> tuple[int, str] | None:
    """The literal a policy writes for `reading` of the goal's minimum; None where the reading has no literal."""
    wording, stated, windows = stated_minimum(goal)
    if wording == "default":
        return {"same_windows": (windows, "windows"), "amount_changed": (windows * 2, "windows")}.get(reading)
    other = "seconds" if wording == "windows" else "windows"
    return {
        "as_stated": (stated, wording),
        "same_windows": (windows, "windows") if wording == "seconds" else (windows * 2, "seconds"),
        "unit_swapped": (stated, other),
        "amount_changed": (stated * 2, wording),
    }[reading]


def _turn(name: str, arguments: dict, index: int) -> dict:
    call = {"id": f"call-{index}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    return {
        "message": {"role": "assistant", "tool_calls": [call]},
        "finish_reason": "tool_calls",
        "completion_tokens": 1,
    }


def _abstention(task_id: str, plan_id: str | None, reason: str, receipt_id: str) -> dict:
    return {
        "task_id": task_id,
        "plan_id": plan_id,
        "status": "abstain",
        "condition_labels": [],
        "condition_values": None,
        "condition_unit": None,
        "contrast_value": None,
        "contrast_unit": None,
        "direction": None,
        "abstention_reason": reason,
        "receipt_id": receipt_id,
    }


def scripted_policy(task_id: str, recording_handle: str, verifier: VerifierSpec, literal: tuple[int, str]):
    """A Chat that inspects, runs QC with the required profile, commits the required plan with `literal` as its
    minimum, measures, and copies the outputs; it answers in text once a call is refused or the result is recorded."""
    required = verifier.required_plan
    plan = required.model_dump(mode="json", exclude={"minimum_count"}) | {
        "minimum": {"amount": literal[0], "unit": literal[1]}
    }

    def chat(messages, tools):
        index = sum(m["role"] == "assistant" for m in messages)
        if index == 0:
            return _turn("inspect_recording", {"recording_handle": recording_handle}, index)
        reply = messages[-1]["content"] if messages[-1]["role"] == "tool" else "Error"
        if reply.startswith("Error") or '"recorded"' in reply:
            return {
                "message": {"role": "assistant", "content": "Done."},
                "finish_reason": "stop",
                "completion_tokens": 1,
            }
        output = json.loads(reply)
        if "channel_names" in output:
            qc = {"roi_profile": required.roi_profile, "apply_supplied_flags": required.apply_supplied_flags}
            return _turn("summarize_qc", {"recording_handle": recording_handle, **qc}, index)
        if "qc_id" in output:
            if output["abstention_reason"] is not None:
                submission = _abstention(task_id, None, output["abstention_reason"], output["qc_id"])
                return _turn("submit_result", {"submission": submission}, index)
            arguments = {"recording_handle": recording_handle, "qc_id": output["qc_id"], "plan": plan}
            return _turn("commit_plan", arguments, index)
        if "plan_id" in output:
            chat.plan_id = output["plan_id"]
            return _turn("compute_spectrum", {"plan_id": output["plan_id"]}, index)
        if output["abstention_reason"] is not None:
            submission = _abstention(task_id, chat.plan_id, output["abstention_reason"], output["receipt_id"])
        else:
            submission = {
                "task_id": task_id,
                "plan_id": chat.plan_id,
                "status": "ok",
                "condition_labels": list(required.contrast),
                "abstention_reason": None,
                "receipt_id": output["receipt_id"],
                **{
                    key: output[key]
                    for key in ("condition_values", "condition_unit", "contrast_value", "contrast_unit", "direction")
                },
            }
        return _turn("submit_result", {"submission": submission}, index)

    chat.plan_id = None
    return chat


def reconcile(public_root: Path, dataset: Path) -> dict:
    """Every case under every reading: production grade, reference prediction and audit reading, with mismatches."""
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    outcomes, mismatches = Counter(), []
    for row in rows:
        verifier = VerifierSpec.model_validate_json(row["verifier_spec"])
        case = load_public_case(public_root, row["task_id"])
        for reading in READINGS:
            literal = reading_literal(case.goal, reading)
            if literal is None:
                continue
            chat = scripted_policy(case.task_id, case.recording_handle, verifier, literal)
            result = run_episode(chat, public_root, case.task_id, verifier, CONTRACT)
            native = {
                "type": "episode",
                "id": case.task_id,
                "success": result["success"],
                "truncated": False,
                "messages": result["messages"],
                "info": {"eeg_grade_reason": result["reason"]},
            }
            record = episode_record(native, verifier, CONTRACT)
            planned = record["commit_attempts"] > 0
            predicted = (not planned) or literal_window_count(*literal) == verifier.required_plan.minimum_count
            checks = {
                "grade_matches_reference": result["success"] == predicted,
                "audit_reads_the_literal": not planned
                or record["first_literal_reading"] == literal_reading(case.goal, literal),
                "tool_count_matches_reference": all(ours == theirs for ours, theirs in record["normalized_commits"]),
            }
            outcomes[(record["wording"], reading, "planned" if planned else "qc_abstention", result["success"])] += 1
            if not all(checks.values()):
                mismatches.append({"task_id": case.task_id, "reading": reading, "literal": literal, **checks})
    return {
        "contract_version": CONTRACT,
        "cases": len(rows),
        "episodes": sum(outcomes.values()),
        "outcomes": [
            {"wording": w, "reading": r, "path": p, "solved": s, "episodes": n}
            for (w, r, p, s), n in sorted(outcomes.items())
        ],
        "mismatches": mismatches,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root", required=True, type=Path, help="Public cases of one frozen cohort")
    parser.add_argument("--dataset", required=True, type=Path, help="Frozen development.jsonl of the same cohort")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = reconcile(args.public_root, args.dataset)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
