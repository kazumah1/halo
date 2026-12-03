"""Validate and run the frozen spectral v4 teacher selection against a protected Jobs endpoint."""

import argparse
import json
import re
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import PublicCase
from projects.eeg.data.demonstrations import export_sft_rows, generate_demonstrations, trajectory_was_nudged
from projects.eeg.data.export_contract import build_contract
from projects.eeg.data.teacher import OpenAICompatibleTeacher, SpendGuard, clarified_tools
from projects.eeg.data.training_mix import parse_minimum_literal

QC_ABSTENTIONS = {"insufficient_metadata", "insufficient_roi_channels"}
MEASURED_ABSTENTIONS = {"insufficient_clean_windows", "unresolvable_band_power"}
TEACHER_ALIAS = "eeg-teacher"
MINIMUM_COVERAGE = {"train": 32, "complete_count_boundary_pairs": 4, "qc_abstentions": 3, "measured_abstentions": 4}


def validate_selection(collection: Path, selection_file: Path, expected_digest: str) -> dict:
    selection_bytes = selection_file.read_bytes()
    if sha256(selection_bytes).hexdigest() != expected_digest:
        raise ValueError("The teacher task list differs from the locked selection")
    selection = json.loads(selection_bytes)
    source_bytes = (collection / "private/manifest.json").read_bytes()
    if sha256(source_bytes).hexdigest() != selection["source_manifest_sha256"]:
        raise ValueError("The source collection differs from the locked selection")
    source = json.loads(source_bytes)
    if source["include_blind"] or source["audit_findings"]:
        raise ValueError("The pilot requires an audited collection without the sealed split")
    train = {task["task_id"]: task for task in source["tasks"] if task["split"] == "train"}
    tasks = selection["tasks"]
    if len(tasks) != 60 or len({task["task_id"] for task in tasks}) != 60:
        raise ValueError("The pilot expects 60 unique selected tasks")
    for selected in tasks:
        task_id = selected["task_id"]
        task = train.get(task_id)
        if task is None or any(task[key] != selected[key] for key in ("lineage_id", "input_digest", "goal_family")):
            raise ValueError(f"Teacher task {task_id} is outside its audited training lineage")
        public_case = load_public_case(collection / "public", task_id)
        if public_case.family != "alpha_compare" or public_case.input_digest != task["input_digest"]:
            raise ValueError(f"Teacher task {task_id} has different public inputs")
        case_file = collection / "public" / task_id / "case.json"
        verifier = collection / "trusted/verifier" / f"{task_id}.json"
        if any(
            sha256(path.read_bytes()).hexdigest() != selected[key]
            for path, key in ((case_file, "case_sha256"), (verifier, "verifier_sha256"))
        ):
            raise ValueError(f"Teacher task {task_id} has a different goal, public metadata or trusted plan")
    return selection


def _matches_literal(trajectory: dict, expected: dict, *, qc_abstention: bool) -> bool:
    plans = [
        json.loads(call["function"]["arguments"])["plan"]["minimum"]
        for message in trajectory["messages"]
        if message["role"] == "assistant"
        for call in message.get("tool_calls", [])
        if call["function"]["name"] == "commit_plan"
    ]
    return plans == ([] if qc_abstention else [expected])


class PilotEligibility:
    name = "spectral-v4-exact-literal-without-nudge-v1"

    def __init__(self, selected: dict[str, dict], *, require_tool_only: bool = False):
        self.selected = selected
        self.require_tool_only = require_tool_only
        if require_tool_only:
            self.name += "-tool-only"

    def rejection(self, case: PublicCase, trajectory: dict) -> str | None:
        if trajectory_was_nudged(trajectory):
            return "nudged"
        if self.require_tool_only and any(
            message["role"] == "assistant" and (message.get("content") or "").strip()
            for message in trajectory["messages"]
        ):
            return "assistant_prose"
        qc_abstention = self.selected[case.task_id]["outcome"] in QC_ABSTENTIONS
        try:
            matches = _matches_literal(trajectory, parse_minimum_literal(case.goal), qc_abstention=qc_abstention)
        except (KeyError, TypeError, ValueError):
            matches = False
        return None if matches else "incorrect_literal_minimum"

    def coverage(self, task_ids: set[str]) -> dict[str, int]:
        tasks = [self.selected[task_id] for task_id in task_ids]
        boundary_pair_sizes = Counter(task["lineage_id"] for task in tasks if task["count_boundary"])
        return {
            "train": len(tasks),
            "complete_count_boundary_pairs": sum(size == 2 for size in boundary_pair_sizes.values()),
            "qc_abstentions": sum(task["outcome"] in QC_ABSTENTIONS for task in tasks),
            "measured_abstentions": sum(task["outcome"] in MEASURED_ABSTENTIONS for task in tasks),
        }

    def missing_coverage(self, task_ids: set[str]) -> list[str]:
        counts = self.coverage(task_ids)
        return [name for name, minimum in MINIMUM_COVERAGE.items() if counts[name] < minimum]

    def stop_reason(self, possible_task_ids: set[str]) -> str | None:
        missing = self.missing_coverage(possible_task_ids)
        return f"unattainable:{','.join(missing)}" if missing else None


def run_teacher_pilot(
    collection: Path,
    selection: dict,
    job_dir: Path,
    export: Path,
    *,
    job_id: str,
    authorized_credits: float,
    receipt_clarification: bool = False,
) -> dict:
    if not re.fullmatch(r"[0-9a-f]{24}", job_id):
        raise ValueError("Use the authenticated Hugging Face Jobs ID for the pinned teacher")
    if not 0 < authorized_credits <= 15:
        raise ValueError("A recorded prepaid authorization within the pilot envelope is required")
    selected = {task["task_id"]: task for task in selection["tasks"]}
    eligibility = PilotEligibility(selected, require_tool_only=receipt_clarification)
    contract = build_contract("v4")
    guard = SpendGuard(job_dir / "teacher-requests.json", authorized_credits, len(selected) * contract.max_turns * 2)
    teacher = OpenAICompatibleTeacher(
        f"https://{job_id}--8000.hf.jobs/v1", TEACHER_ALIAS, "HF_TOKEN", guard, timeout=35.0
    )
    request_template = {"provider": "huggingface_jobs", "model": TEACHER_ALIAS, "temperature": 0.0, "max_tokens": 1024}
    task_ids = list(selected)
    if receipt_clarification:
        request_template["teacher_tools"] = clarified_tools(contract.tools)
        first_by_outcome = {}
        for task_id, task in selected.items():
            first_by_outcome.setdefault(task["outcome"], task_id)
        task_ids = list(dict.fromkeys([*first_by_outcome.values(), *task_ids]))
    summary = generate_demonstrations(
        job_dir,
        collection,
        contract,
        teacher,
        request_template,
        task_ids,
        max_attempts=2,
        policy=eligibility,
    )
    paths = []
    for task_id, accepted in sorted(summary["accepted_trajectories"].items()):
        path = job_dir / "trajectories" / task_id / f"a{accepted['attempt']}.json"
        if sha256(path.read_bytes()).hexdigest() != accepted["trajectory_sha256"]:
            raise ValueError(f"Accepted trajectory changed for {task_id}")
        paths.append(path)
    counts = export_sft_rows(paths, export, collection, contract)
    exported = json.loads((export / "manifest.json").read_bytes())
    kept = {row["task_id"] for row in exported["provenance"]}
    coverage = eligibility.coverage(kept)
    missing = eligibility.missing_coverage(kept)
    report = {
        "job_id": job_id,
        "selected": len(selected),
        "accepted_by_replay": len(summary["replay_accepted"]),
        "literal_minimum_rejections": [
            {"task_id": entry["task_id"], "attempt": entry["attempt"]}
            for entry in summary["policy_rejections"]
            if entry["reason"] == "incorrect_literal_minimum"
        ],
        "policy_rejections": dict(Counter(entry["reason"] for entry in summary["policy_rejections"])),
        "early_stop": summary["stop_reason"],
        "unattempted": summary["unattempted"],
        "exported": counts,
        **{key: value for key, value in coverage.items() if key != "train"},
        "missing_coverage": missing,
        "usable_for_pilot": not missing and counts["test"] == 0,
    }
    (job_dir / "pilot-report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--job-id")
    parser.add_argument("--authorized-credits", type=float)
    parser.add_argument("--job-dir", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--receipt-clarification", action="store_true")
    args = parser.parse_args()
    selection = validate_selection(args.collection, args.selection, args.selection_sha256)
    if not args.job_id:
        sys.stdout.write(json.dumps({"validated_tasks": len(selection["tasks"]), "requests": 0}) + "\n")
        return
    if args.authorized_credits is None or args.job_dir is None or args.export is None:
        parser.error("a live teacher run requires --authorized-credits, --job-dir and --export")
    report = run_teacher_pilot(
        args.collection,
        selection,
        args.job_dir,
        args.export,
        job_id=args.job_id,
        authorized_credits=args.authorized_credits,
        receipt_clarification=args.receipt_clarification,
    )
    sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")
    sys.exit(0 if report["usable_for_pilot"] else 1)


if __name__ == "__main__":
    main()
