"""Independent audit of minimum-count development pairs: wording, required plans, reference outcomes and v2 grades.

Expectations come from the goal text and the reference, never from the generator; the generator's pair manifest
only says which tasks are paired.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from projects.eeg.contracts.loading import load_public_case, load_signal
from projects.eeg.contracts.records import AnalysisPlan, PublicCase, Submission, VerifierSpec
from projects.eeg.environment.episode import SpectralEpisode
from projects.eeg.reference.adapter import reference_result

DEFAULT_MINIMUM = 10
SECONDS_PER_WINDOW = 2
CONTRACT_VERSION = "v2"
MINIMUM_CLAUSE = re.compile(r"\b(\d+) clean (seconds|windows)\b")
PER_TASK_CASE_FIELDS = {"task_id", "recording_handle", "goal"}
ANSWERABLE = "answerable"


def requested_minimum(goal: str) -> int:
    """Clean windows per condition that the goal asks for; DEFAULT_MINIMUM when it names none."""
    clauses = MINIMUM_CLAUSE.findall(goal)
    if not clauses:
        return DEFAULT_MINIMUM
    if len(clauses) > 1:
        raise ValueError(f"goal states more than one minimum: {goal!r}")
    count, unit = int(clauses[0][0]), clauses[0][1]
    if unit == "windows":
        return count
    if count % SECONDS_PER_WINDOW:
        raise ValueError(f"{count} clean seconds is not a whole number of windows")
    return count // SECONDS_PER_WINDOW


def measure_episode(public_root: Path, case: PublicCase, plan: AnalysisPlan, contract_version: str):
    """Run QC and, when it passes, commit and compute; returns (episode, plan_id, qc, output or None)."""
    episode = SpectralEpisode(public_root, case, contract_version=contract_version)
    qc = episode.summarize_qc(case.recording_handle, plan.roi_profile, plan.apply_supplied_flags)
    if qc["abstention_reason"] is not None:
        return episode, None, qc, None
    plan_id = episode.commit_plan(case.recording_handle, qc["qc_id"], plan)["plan_id"]
    return episode, plan_id, qc, episode.compute_spectrum(plan_id)


def _abstention(task_id: str, plan_id: str | None, reason: str, receipt_id: str) -> Submission:
    return Submission(
        task_id=task_id,
        plan_id=plan_id,
        status="abstain",
        condition_labels=[],
        condition_values=None,
        condition_unit=None,
        contrast_value=None,
        contrast_unit=None,
        direction=None,
        abstention_reason=reason,
        receipt_id=receipt_id,
    )


def verbatim_submission(
    task_id: str, plan: AnalysisPlan, plan_id: str | None, qc: dict, output: dict | None
) -> Submission:
    """The submission a policy makes by copying the tool outputs unchanged, for the plan it committed."""
    if output is None:
        return _abstention(task_id, None, qc["abstention_reason"], qc["qc_id"])
    if output["abstention_reason"] is not None:
        return _abstention(task_id, plan_id, output["abstention_reason"], output["receipt_id"])
    return Submission(
        task_id=task_id,
        plan_id=plan_id,
        status="ok",
        condition_labels=list(plan.contrast),
        condition_values=output["condition_values"],
        condition_unit=output["condition_unit"],
        contrast_value=output["contrast_value"],
        contrast_unit=output["contrast_unit"],
        direction=output["direction"],
        abstention_reason=None,
        receipt_id=output["receipt_id"],
    )


def _verbatim_grade(public_root: Path, case: PublicCase, plan: AnalysisPlan, verifier: VerifierSpec):
    episode, plan_id, qc, output = measure_episode(public_root, case, plan, CONTRACT_VERSION)
    episode.submit_result(verbatim_submission(case.task_id, plan, plan_id, qc, output))
    return episode.grade(verifier), output


def _outcome(result: dict) -> str:
    return ANSWERABLE if result["status"] == "ok" else result["reason"]


def _binding_accepted(result: dict) -> int | None:
    conditions = result.get("conditions") or {}
    return min((c["n_accepted"] for c in conditions.values()), default=None)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tool_numbers(output: dict | None) -> dict | None:
    return None if output is None else {k: v for k, v in output.items() if k != "receipt_id"}


def _task_record(public_root: Path, row: dict) -> dict:
    verifier = VerifierSpec.model_validate_json(row["verifier_spec"])
    case = load_public_case(public_root, row["task_id"])
    plan = verifier.required_plan
    result = reference_result(case, load_signal(public_root, case), plan)
    grade, output = _verbatim_grade(public_root, case, plan, verifier)
    return {
        "case": case,
        "verifier": verifier,
        "plan": plan,
        "result": result,
        "outcome": _outcome(result),
        "binding": _binding_accepted(result),
        "grade": grade,
        "tool": _tool_numbers(output),
        "signal_sha256": _sha256(public_root / row["task_id"] / "signal.npy"),
        "goal_minimum": requested_minimum(case.goal),
    }


def _pair_findings(public_root: Path, pair: dict, tasks: dict[str, dict]) -> tuple[list[str], dict]:
    a, b = (tasks[task_id] for task_id in pair["task_ids"])
    name, found = pair["pair_id"], []
    shared = {k: v for k, v in a["case"].model_dump().items() if k not in PER_TASK_CASE_FIELDS}
    if shared != {k: v for k, v in b["case"].model_dump().items() if k not in PER_TASK_CASE_FIELDS}:
        found.append(f"{name}: public metadata differs beyond task_id, recording_handle and goal")
    if a["signal_sha256"] != b["signal_sha256"]:
        found.append(f"{name}: members do not share the recording bytes")
    if MINIMUM_CLAUSE.sub("<minimum>", a["case"].goal) != MINIMUM_CLAUSE.sub("<minimum>", b["case"].goal):
        found.append(f"{name}: goals differ outside the minimum clause")
    if a["plan"].model_copy(update={"minimum_count": 0}) != b["plan"].model_copy(update={"minimum_count": 0}):
        found.append(f"{name}: required plans differ outside minimum_count")
    for member in (a, b):
        if member["plan"].minimum_count != member["goal_minimum"]:
            found.append(
                f"{name}: {member['case'].task_id} requires {member['plan'].minimum_count} windows "
                f"but its goal asks for {member['goal_minimum']}"
            )
        expected = pair["expected_outcomes"].get(member["case"].task_id)
        if member["outcome"] != expected:
            found.append(
                f"{name}: manifest outcome {expected} for {member['case'].task_id}, reference {member['outcome']}"
            )
    # The same verbatim answer must earn the same grade under both members' verifiers exactly when their plans agree.
    try:
        cross_reward = _verbatim_grade(public_root, b["case"], a["plan"], b["verifier"])[0].reward
    except ValueError:  # a tool refused the other member's plan, so it earns nothing
        cross_reward = 0
    same_plan = a["plan"] == b["plan"]
    flipped = a["outcome"] != b["outcome"]
    if cross_reward != int(same_plan):
        found.append(f"{name}: plan of {a['case'].task_id} earns {cross_reward} on {b['case'].task_id}")
    if same_plan and (flipped or a["result"].get("condition_values") != b["result"].get("condition_values")):
        found.append(f"{name}: identical plans on one recording give different reference results")
    if same_plan and a["tool"] != b["tool"]:
        found.append(f"{name}: identical plans on one recording give different v2 tool outputs")
    low, high = sorted((a, b), key=lambda m: m["plan"].minimum_count)
    if not same_plan:
        supported = (
            low["outcome"] == ANSWERABLE
            and low["binding"] is not None
            and low["plan"].minimum_count <= low["binding"] < high["plan"].minimum_count
        )
        if flipped != supported:
            found.append(
                f"{name}: outcome flip {flipped} but binding accepted count {low['binding']} "
                f"{'supports' if supported else 'does not support'} one"
            )
        if flipped and high["outcome"] != "insufficient_clean_windows":
            found.append(f"{name}: raising the minimum changed the outcome to {high['outcome']}")
        if (
            not flipped
            and low["outcome"] == ANSWERABLE
            and low["result"]["condition_values"] != high["result"]["condition_values"]
        ):
            found.append(f"{name}: raising the minimum changed the reference values")
    relation = (
        "same_plan_same_outcome"
        if same_plan
        else ("minimum_only_outcome_changes" if flipped else "minimum_only_outcome_same")
    )
    if relation != pair["relation"]:
        found.append(f"{name}: manifest relation {pair['relation']} but the audit finds {relation}")
    summary = {
        "kind": pair["kind"],
        "relation": relation,
        "minimums": [a["plan"].minimum_count, b["plan"].minimum_count],
        "outcomes": [a["outcome"], b["outcome"]],
        "binding_accepted": low["binding"],
        "cross_reward": cross_reward,
    }
    return found, summary


def _digests(root: Path) -> tuple[set[str], set[str]]:
    task_ids, signals = set(), set()
    for case_dir in root.iterdir():
        if (case_dir / "case.json").is_file():
            task_ids.add(case_dir.name)
            signals.add(_sha256(case_dir / "signal.npy"))
    return task_ids, signals


def audit(public_root: Path, dataset: Path, pairs_path: Path, against: list[Path]) -> dict:
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    tasks = {row["task_id"]: _task_record(public_root, row) for row in rows}
    pairs = json.loads(pairs_path.read_text())["pairs"]
    findings = [
        f"{task_id}: verbatim v2 tool output earns {t['grade'].reward} ({t['grade'].reason})"
        for task_id, t in tasks.items()
        if t["grade"].reward != 1
    ]
    summaries = []
    for pair in pairs:
        found, summary = _pair_findings(public_root, pair, tasks)
        findings += found
        summaries.append({"pair_id": pair["pair_id"], **summary})
    paired = Counter(task_id for pair in pairs for task_id in pair["task_ids"])
    findings += [f"{task_id}: in {n} pairs, not 2" for task_id, n in paired.items() if n != 2]
    findings += [f"{task_id}: in the dataset but in no pair" for task_id in set(tasks) - set(paired)]
    own_ids = set(tasks)
    own_signals = {t["signal_sha256"] for t in tasks.values()}
    for root in against:
        other_ids, other_signals = _digests(root)
        if own_ids & other_ids or own_signals & other_signals:
            findings.append(f"{root}: shares task IDs or recording bytes with the pairs")
    return {
        "contract_version": CONTRACT_VERSION,
        "cases": len(tasks),
        "pairs": len(pairs),
        "recordings": len(own_signals),
        "pairs_by_kind_and_relation": dict(Counter(f"{s['kind']}:{s['relation']}" for s in summaries)),
        "outcomes": dict(Counter(t["outcome"] for t in tasks.values())),
        "verbatim_v2_solved": sum(t["grade"].reward for t in tasks.values()),
        "flip_binding_accepted": sorted(s["binding_accepted"] for s in summaries if "changes" in s["relation"]),
        "same_outcome_step_binding_accepted": sorted(
            s["binding_accepted"] for s in summaries if s["relation"] == "minimum_only_outcome_same"
        ),
        "checked_against": [str(root) for root in against],
        "findings": findings,
        "pairs_detail": summaries,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path, help="Frozen development.jsonl")
    parser.add_argument(
        "--pairs", required=True, type=Path, help="Generator pair manifest (trusted/minimum_pairs.json)"
    )
    parser.add_argument("--against", type=Path, action="append", default=[], help="Public root of a prior collection")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.public_root, args.dataset, args.pairs, args.against)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    raise SystemExit(1 if report["findings"] else 0)
