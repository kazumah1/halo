"""Aggregate abstention accuracy and missing plan IDs from matched native episodes."""

import argparse
import json
from pathlib import Path

from projects.eeg.evaluation.matched_comparison import _episodes, expected_outcomes
from projects.eeg.evaluation.trajectory_audit import _arguments, _tool_calls


def null_plan_after_commit(messages: list[dict]) -> int:
    committed = False
    count = 0
    for call, reply in _tool_calls(messages):
        name = call["function"]["name"]
        if name == "commit_plan" and reply and not reply.startswith("Error"):
            plan_id = json.loads(reply).get("plan_id")
            committed |= bool(plan_id)
        if name == "submit_result" and committed:
            submission = (_arguments(call) or {}).get("submission")
            if (
                isinstance(submission, dict)
                and submission.get("status") == "abstain"
                and "plan_id" in submission
                and submission["plan_id"] is None
            ):
                count += 1
    return count


def summarize(cases: dict, archive: Path) -> dict:
    """Count by expected class without exporting case identifiers."""
    rows = _episodes(archive)
    if len(rows) != len(cases) or {row["id"] for row in rows} != cases.keys():
        raise ValueError("Native episodes must cover each frozen case exactly once")
    counts = {
        reason: {"episodes": 0, "solved": 0, "null_plan_episodes": 0, "null_plan_calls": 0}
        for reason in sorted({case["expected"] for case in cases.values()})
    }
    for row in rows:
        if row.get("generation_error") is not None or type(row["success"]) is not bool:
            raise ValueError("Abstention audit requires a graded episode without infrastructure errors")
        outcome = counts[cases[row["id"]]["expected"]]
        calls = null_plan_after_commit(row["messages"])
        outcome["episodes"] += 1
        outcome["solved"] += row["success"]
        outcome["null_plan_episodes"] += calls > 0
        outcome["null_plan_calls"] += calls
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--run", action="append", required=True, nargs=3, metavar=("SEED", "BASE", "TRAINED"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cases = expected_outcomes(args.public_root, args.dataset)
    summary = {
        seed: {"base": summarize(cases, Path(base)), "trained": summarize(cases, Path(trained))}
        for seed, base, trained in args.run
    }
    with args.output.open("x") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
