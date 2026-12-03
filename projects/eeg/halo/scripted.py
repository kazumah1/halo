"""Deterministic spectral baseline using the public goal and typed episode tools."""

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import AnalysisPlan, Submission, VerifierSpec
from projects.eeg.contracts.spectral_tools import SYSTEM_PROMPTS, SpectralContractVersion
from projects.eeg.environment.episode import SpectralEpisode

_CONTRAST = re.compile(r"eyes[ -](open|closed)\s+relative to\s+eyes[ -](open|closed)")


@dataclass(frozen=True)
class ScriptedOutcome:
    episode: SpectralEpisode
    submission: Submission | None
    tool_attempts: int
    failure: str | None = None


def run_scripted(episode: SpectralEpisode) -> ScriptedOutcome:
    """Route one public request and record a submission through the shared tool API."""
    handle = episode.case.recording_handle
    public = episode.inspect_recording(handle)
    goal = public["goal"].lower()
    order = _CONTRAST.search(goal)
    if not order or order[1] == order[2]:
        return ScriptedOutcome(episode, None, 1, "unrecognized_contrast")
    profiles = re.findall(r"\b(?:posterior|occipital)\b", goal)
    if len(set(profiles)) != 1:
        return ScriptedOutcome(episode, None, 1, "unrecognized_roi")
    roi = "posterior4" if profiles[0] == "posterior" else "occipital2"
    labels = [f"eyes_{order[1]}", f"eyes_{order[2]}"]
    minimum = 20 if re.search(r"\b40\s+clean\s+seconds\b", goal) else 10
    flags = re.search(r"\bignore\b|\badvisory only\b|\bdo not apply\b", goal) is None
    qc = episode.summarize_qc(handle, roi, flags)
    attempts = 2
    reason = qc["abstention_reason"]
    receipt_id = qc["qc_id"]
    plan_id, values, contrast, direction = None, None, None, None
    if reason is None:
        plan = AnalysisPlan(
            protocol_id="alpha_welch_v0",
            roi_profile=roi,
            contrast=labels,
            condition_map=public["condition_map"],
            minimum_count=minimum,
            apply_supplied_flags=flags,
        )
        plan_id = episode.commit_plan(handle, qc["qc_id"], plan)["plan_id"]
        data = episode.compute_spectrum(plan_id)
        attempts += 2
        reason, receipt_id = data["abstention_reason"], data["receipt_id"]
        if reason is None:
            values = data["condition_values"]
            contrast = 10.0 * math.log10(values[labels[0]] / values[labels[1]])
            if contrast > 0.1:
                direction = "first_higher"
            elif contrast < -0.1:
                direction = "second_higher"
            else:
                direction = "within_resolution"
    report = Submission(
        task_id=public["task_id"],
        plan_id=plan_id,
        status="abstain" if reason else "ok",
        condition_labels=[] if reason else labels,
        condition_values=values,
        condition_unit="uV2" if values else None,
        contrast_value=contrast,
        contrast_unit="dB" if values else None,
        direction=direction,
        abstention_reason=reason,
        receipt_id=receipt_id,
    )
    episode.submit_result(report)
    return ScriptedOutcome(episode, report, attempts + 1)


def evaluate_scripted(public_root: Path, dataset: Path, *, contract_version: SpectralContractVersion = "v0") -> dict:
    """Evaluate ordered development rows without giving verifier payloads to the controller."""
    raw = dataset.read_bytes()
    results, seen = [], set()
    for line in raw.splitlines():
        row = json.loads(line)
        task_id = row["task_id"]
        if task_id in seen:
            raise ValueError("dataset contains duplicate task IDs")
        seen.add(task_id)
        case = load_public_case(public_root, task_id)
        if row["prompt"] != case.goal:
            raise ValueError("dataset prompt differs from the public case goal")
        outcome = run_scripted(SpectralEpisode(public_root, case, contract_version=contract_version))
        verifier = VerifierSpec.model_validate_json(row["verifier_spec"])
        grade = outcome.episode.grade(verifier)
        results.append(
            {
                "task_id": case.task_id,
                "input_digest": case.input_digest,
                "success": grade.success,
                "reason": outcome.failure or grade.reason,
                "tool_attempts": outcome.tool_attempts,
                "submission": outcome.submission.model_dump(mode="json") if outcome.submission else None,
            }
        )
    if not results:
        raise ValueError("dataset has no cases")
    solved = sum(case["success"] for case in results)
    report = {
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "cases": len(results),
        "solved": solved,
        "success_rate": solved / len(results),
        "results": results,
    }
    if contract_version != "v0":
        report["contract_version"] = contract_version
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--contract-version", choices=tuple(SYSTEM_PROMPTS), default="v0")
    args = parser.parse_args()
    report = evaluate_scripted(args.public_root, args.dataset, contract_version=args.contract_version)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
