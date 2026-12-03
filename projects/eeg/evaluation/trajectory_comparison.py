"""Matched comparison of two audited contract runs on the same cohort: per-task transitions and recovery rates.

Each side is a trajectory_audit report of one cohort. The two must name the same tasks with the same goals and
required plans; one cohort per comparison, so the original and supplemental cohorts are never pooled.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from projects.eeg.evaluation.trajectory_audit import UNIT_ERRORS, audit, failure_bucket, primary_cause

EXAMPLES = 5


def _ids(task_ids) -> list[str]:
    return sorted(task_ids)[:EXAMPLES]


def _matched(before: dict, after: dict) -> list[tuple[dict, dict]]:
    """Episode pairs by task; raises unless both runs cover the same tasks with the same goals and required plans."""
    earlier = {r["task_id"]: r for r in before["episodes"]}
    later = {r["task_id"]: r for r in after["episodes"]}
    if earlier.keys() != later.keys():
        raise ValueError("the two runs cover different tasks")
    for task_id, record in earlier.items():
        if (record["goal"], record["required_plan"]) != (later[task_id]["goal"], later[task_id]["required_plan"]):
            raise ValueError(f"{task_id}: goal or required plan differs between the runs")
    return [(earlier[task_id], later[task_id]) for task_id in sorted(earlier)]


def _unit_state(record: dict) -> str:
    if not record["first_plan_parsed"]:
        return "unparsed"
    return "unit_error" if record["first_minimum_error"] in UNIT_ERRORS else "no_unit_error"


def _unit_transition(before: dict, after: dict) -> str:
    states = (_unit_state(before), _unit_state(after))
    return {
        ("unit_error", "no_unit_error"): "fixed",
        ("no_unit_error", "unit_error"): "introduced",
        ("unit_error", "unit_error"): "persisted",
        ("no_unit_error", "no_unit_error"): "correct_in_both",
    }.get(states, "unparsed_in_either")


def _solve_transition(before: dict, after: dict) -> str:
    return {
        (True, True): "both",
        (True, False): "before_only",
        (False, True): "after_only",
        (False, False): "neither",
    }[(before["solved"], after["solved"])]


def _run(records: list[dict]) -> dict:
    """The four outcome families of one run, counted per episode."""
    refused = [r for r in records if r["plan_refusals"]]
    texted = [r for r in records if r["text_replies"]]
    bad = [r for r in records if r["submit_errors"]]
    failed = [r for r in records if not r["solved"]]
    return {
        "contract_version": records[0]["contract_version"],
        "first_plan_unit_errors": {
            "parsed_first_plans": sum(r["first_plan_parsed"] for r in records),
            **{kind: sum(r["first_minimum_error"] == kind for r in records) for kind in UNIT_ERRORS},
            "other_minimum": sum(r["first_minimum_error"] == "other_minimum" for r in records),
        },
        "first_plan_literal_readings": dict(
            Counter(r["first_literal_reading"] for r in records if r["first_literal_reading"] is not None)
        ),
        "refused_plan_correction": {
            "episodes": len(refused),
            "recommitted": sum(r["recovery_attempts"] > 0 for r in refused),
            "reached_required_plan": sum(r["correct_plan_after_refusal"] for r in refused),
            "solved": sum(r["solved"] for r in refused),
        },
        "text_reply_recovery": {
            "episodes": len(texted),
            "continued": sum(r["continued_after_text"] for r in texted),
            "submitted_after": sum(r["submitted_after_text"] for r in texted),
            "recorded_after": sum(r["recorded_after_text"] for r in texted),
            "solved": sum(r["solved"] for r in texted),
        },
        "submission_error_recovery": {
            "episodes": len(bad),
            "kinds": dict(Counter(kind for r in bad for kind in r["submit_errors"])),
            "recorded_after": sum(r["submission_recorded"] for r in bad),
            "solved": sum(r["solved"] for r in bad),
        },
        "missing_submissions": sum(r["submit_attempts"] == 0 for r in records),
        "solved": sum(r["solved"] for r in records),
        "failure_causes": dict(Counter(primary_cause(r) for r in failed)),
        "split": dict(Counter(failure_bucket(r) for r in failed)),
    }


def compare(before: dict, after: dict) -> dict:
    """Per-run outcome families and per-task transitions between two audits of one cohort."""
    pairs = _matched(before, after)
    unit = Counter(_unit_transition(b, a) for b, a in pairs)
    solves = Counter(_solve_transition(b, a) for b, a in pairs)
    by_wording = {}
    for wording in sorted({b["wording"] for b, _ in pairs}):
        group = [(b, a) for b, a in pairs if b["wording"] == wording]
        by_wording[wording] = {
            "cases": len(group),
            "unit_errors": [sum(_unit_state(r) == "unit_error" for r in side) for side in zip(*group, strict=True)],
            "solved": [sum(r["solved"] for r in side) for side in zip(*group, strict=True)],
        }
    return {
        "cases": len(pairs),
        "runs": {"before": _run([b for b, _ in pairs]), "after": _run([a for _, a in pairs])},
        "first_plan_unit_errors": {
            "transitions": dict(unit),
            "examples": {
                kind: _ids(b["task_id"] for b, a in pairs if _unit_transition(b, a) == kind)
                for kind in ("fixed", "introduced", "persisted")
            },
        },
        "solves": {
            "transitions": dict(solves),
            "examples": {
                kind: _ids(b["task_id"] for b, a in pairs if _solve_transition(b, a) == kind)
                for kind in ("after_only", "before_only")
            },
        },
        "by_wording": by_wording,
        "after_failures": {
            cause: _ids(a["task_id"] for _, a in pairs if primary_cause(a) == cause)
            for cause in sorted({primary_cause(a) for _, a in pairs if not a["solved"]})
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, type=Path, help="Trajectories JSONL(.gz) of the earlier contract")
    parser.add_argument("--after", required=True, type=Path, help="Trajectories JSONL(.gz) of the later contract")
    parser.add_argument("--before-dataset", required=True, type=Path, help="Frozen development.jsonl of the cohort")
    parser.add_argument("--after-dataset", required=True, type=Path, help="Frozen development.jsonl of the later run")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    before, after = audit(args.before, args.before_dataset), audit(args.after, args.after_dataset)
    report = {"comparison": compare(before, after), "before": before["summary"], "after": after["summary"]}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
