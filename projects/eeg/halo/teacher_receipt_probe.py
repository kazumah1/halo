"""Probe a teacher-only receipt clarification on matched attempts from the failed pilot."""

import argparse
import json
import re
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.data.demonstrations import generate_demonstrations
from projects.eeg.data.export_contract import build_contract
from projects.eeg.data.teacher import OpenAICompatibleTeacher, SpendGuard, clarified_tools
from projects.eeg.halo.teacher_pilot import TEACHER_ALIAS, PilotEligibility, validate_selection


def matched_probe_tasks(selection: dict, ledger: Path, ledger_sha256: str) -> dict[str, dict]:
    payload = ledger.read_bytes()
    if sha256(payload).hexdigest() != ledger_sha256:
        raise ValueError("Teacher probe ledger differs from the locked pilot evidence")
    observed = list(dict.fromkeys(json.loads(line)["task_id"] for line in payload.splitlines()))
    by_task = {task["task_id"]: task for task in selection["tasks"]}
    if len(observed) != 6 or not set(observed).issubset(by_task):
        raise ValueError("The probe requires the six observed pilot tasks from the frozen selection")
    selected = {task_id: by_task[task_id] for task_id in observed}
    if Counter(task["outcome"] for task in selected.values()) != {"answerable": 3, "insufficient_clean_windows": 3}:
        raise ValueError("The probe requires three answerable controls and three measured abstentions")
    return selected


def run_probe(collection: Path, selected: dict[str, dict], job_dir: Path, *, job_id: str, credit_cap: float) -> dict:
    if not re.fullmatch(r"[0-9a-f]{24}", job_id) or not 0 < credit_cap <= 0.84:
        raise ValueError("The probe requires a protected Jobs ID and a prepaid cap of at most $0.84")
    contract = build_contract("v4")
    guard = SpendGuard(job_dir / "teacher-requests.json", credit_cap, len(selected) * contract.max_turns)
    teacher = OpenAICompatibleTeacher(
        f"https://{job_id}--8000.hf.jobs/v1", TEACHER_ALIAS, "HF_TOKEN", guard, timeout=35.0
    )
    tools = clarified_tools(contract.tools)
    summary = generate_demonstrations(
        job_dir,
        collection,
        contract,
        teacher,
        {
            "provider": "huggingface_jobs",
            "model": TEACHER_ALIAS,
            "temperature": 0.0,
            "max_tokens": 1024,
            "teacher_tools": tools,
        },
        list(selected),
        max_attempts=1,
    )
    eligibility = PilotEligibility(selected, require_tool_only=True)
    eligible = Counter()
    rejections = Counter()
    for task_id in summary["accepted"]:
        public = load_public_case(collection / "public", task_id)
        trajectory = json.loads((job_dir / "trajectories" / task_id / "a0.json").read_bytes())
        rejection = eligibility.rejection(public, trajectory)
        if rejection:
            rejections[rejection] += 1
        else:
            eligible[selected[task_id]["outcome"]] += 1
    report = {
        "job_id": job_id,
        "tasks": len(selected),
        "accepted_by_replay": len(summary["accepted"]),
        "fully_eligible_by_outcome": dict(eligible),
        "policy_rejections": dict(rejections),
        "grade_failures": summary["rejected_by_reason"],
        "all_matched_tasks_eligible": sum(eligible.values()) == len(selected),
    }
    (job_dir / "probe-report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--ledger-sha256", required=True)
    parser.add_argument("--job-id")
    parser.add_argument("--job-dir", type=Path)
    parser.add_argument("--credit-cap", type=float)
    args = parser.parse_args()
    selection = validate_selection(args.collection, args.selection, args.selection_sha256)
    selected = matched_probe_tasks(selection, args.ledger, args.ledger_sha256)
    if args.job_id is None:
        sys.stdout.write(json.dumps({"validated_probe_tasks": len(selected), "requests": 0}) + "\n")
        return
    if args.job_dir is None or args.credit_cap is None:
        parser.error("a live probe requires --job-dir and --credit-cap")
    report = run_probe(args.collection, selected, args.job_dir, job_id=args.job_id, credit_cap=args.credit_cap)
    sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")
    raise SystemExit(0 if report["all_matched_tasks_eligible"] else 1)


if __name__ == "__main__":
    main()
