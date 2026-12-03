"""Build a separate training export with terminal QC tool-call projections."""

import argparse
import json
import sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import VerifierSpec
from projects.eeg.data.demonstrations import export_sft_rows, trajectory_was_nudged, verify_trajectory
from projects.eeg.data.export_contract import build_contract
from projects.eeg.halo.teacher_pilot import QC_ABSTENTIONS, PilotEligibility, validate_selection


def project_terminal_qc(trajectory: dict) -> dict | None:
    """Clear prose only from the final successful QC submission turn."""
    if trajectory["termination"] != "submitted" or trajectory_was_nudged(trajectory):
        return None
    messages = trajectory["messages"]
    if len(messages) < 8:
        return None
    turn, result = messages[-2:]
    calls = turn.get("tool_calls") or []
    if (
        turn["role"] != "assistant"
        or not (turn.get("content") or "").strip()
        or len(calls) != 1
        or calls[0]["function"]["name"] != "submit_result"
        or result["role"] != "tool"
        or result.get("tool_call_id") != calls[0]["id"]
        or json.loads(result["content"]).get("recorded") is not True
        or any(m["role"] == "assistant" and (m.get("content") or "").strip() for m in messages[:-2])
    ):
        return None
    submission = json.loads(calls[0]["function"]["arguments"])["submission"]
    if (
        submission["status"] != "abstain"
        or submission["plan_id"] is not None
        or submission["abstention_reason"] not in QC_ABSTENTIONS
    ):
        return None
    projected = deepcopy(trajectory)
    projected["messages"][-2]["content"] = None
    return projected


def build_projection(collection: Path, selection: dict, job: Path, raw_export: Path, output: Path) -> dict:
    """Reverify raw and projected trajectories while preserving the original run."""
    output.mkdir()
    edited = output / "projected-trajectories"
    edited.mkdir()
    selected = {task["task_id"]: task for task in selection["tasks"]}
    public = collection / "public"
    contract = build_contract("v4")
    policy = PilotEligibility(selected, require_tool_only=True)
    ledger = {
        (row["task_id"], row["attempt"]): row
        for row in map(json.loads, (job / "ledger.jsonl").read_text().splitlines())
    }
    raw_manifest_bytes = (raw_export / "manifest.json").read_bytes()
    raw_manifest = json.loads(raw_manifest_bytes)
    kept = {row["task_id"]: row["trajectory_sha256"] for row in raw_manifest["provenance"]}
    original_coverage = policy.coverage(set(kept))
    if policy.missing_coverage(set(kept)) != ["qc_abstentions"]:
        raise ValueError("The source export must meet the pilot coverage thresholds except for QC")
    paths, changes = [], []
    for (task_id, attempt), row in sorted(ledger.items()):
        if not row["grade_success"]:
            continue
        source = job / "trajectories" / task_id / f"a{attempt}.json"
        parent = sha256(source.read_bytes()).hexdigest()
        if parent != row["trajectory_sha256"]:
            raise ValueError("Source trajectory differs from the ledger")
        if kept.get(task_id) == parent:
            paths.append(source)
            continue
        if (
            task_id in kept
            or selected[task_id]["outcome"] not in QC_ABSTENTIONS
            or row.get("policy_rejection") != "assistant_prose"
        ):
            continue
        raw = json.loads(source.read_bytes())
        projected = project_terminal_qc(raw)
        if projected is None:
            continue
        case = load_public_case(public, task_id)
        verifier = VerifierSpec.model_validate_json((collection / "trusted/verifier" / f"{task_id}.json").read_bytes())
        if (
            not verify_trajectory(case, verifier, source, public, contract).success
            or policy.rejection(case, raw) != "assistant_prose"
            or policy.rejection(case, projected) is not None
        ):
            raise ValueError("Source or projected QC trajectory failed verification")
        treatment = {
            "method": "remove_terminal_qc_assistant_prose",
            "source_attempt": attempt,
            "source_trajectory_sha256": parent,
        }
        projected["teacher"] = {**raw["teacher"], "projection": treatment}
        destination = edited / f"{task_id}.json"
        destination.write_text(json.dumps(projected, indent=2, sort_keys=True) + "\n")
        paths.append(destination)
        kept[task_id] = sha256(destination.read_bytes()).hexdigest()
        changes.append({"task_id": task_id, "trajectory_sha256": kept[task_id], **treatment})
    if policy.missing_coverage(set(kept)):
        raise ValueError("The projected supplement does not meet the pilot coverage thresholds")
    export = output / "export"
    counts = export_sft_rows(paths, export, collection, contract)
    manifest = json.loads((export / "manifest.json").read_bytes())
    if (
        counts != {"train": len(kept), "test": 0}
        or {row["task_id"]: row["trajectory_sha256"] for row in manifest["provenance"]} != kept
    ):
        raise ValueError("A raw or projected trajectory did not survive exact replay and export")
    report = {
        "source_export_manifest_sha256": sha256(raw_manifest_bytes).hexdigest(),
        "source_coverage": original_coverage,
        "projections": changes,
        "export_manifest_sha256": sha256((export / "manifest.json").read_bytes()).hexdigest(),
        "coverage": policy.coverage(set(kept)),
    }
    (output / "projection-report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--raw-export", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = validate_selection(args.collection, args.selection, args.selection_sha256)
    report = build_projection(args.collection, selection, args.job, args.raw_export, args.output)
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
