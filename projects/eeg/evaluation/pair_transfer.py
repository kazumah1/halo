"""Independent pair-level scoring for the fresh alpha transfer study (research/transfer-study.md).

Each lineage holds one pair of tasks on one recording. A pair counts only when both members do. Repetitions are
averaged within a lineage before the arms are paired, and the bootstrap resamples whole lineages within pair type, so
both tasks from a recording always move together. Decision metrics read the tool transcript against this branch's
reference and do not depend on a recorded submission or a passing grade.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from projects.eeg.contracts.loading import load_public_case, load_signal
from projects.eeg.contracts.records import AnalysisPlan, VerifierSpec
from projects.eeg.contracts.spectral_tools import SUBMISSION_TEXT_NUDGE
from projects.eeg.evaluation.checklist import CHECKLIST_META_KEY, checklist_provenance
from projects.eeg.evaluation.matched_comparison import BOOTSTRAP_DRAWS, CONFIDENCE, exact_sign_test
from projects.eeg.evaluation.trajectory_audit import _flags_supplied, _plan, _refused, _wrong_fields
from projects.eeg.reference.adapter import reference_result
from projects.eeg.reference.qc import MIN_RETENTION

CONTRACT_VERSION = "v4"
PAIR_TYPES = ("invariant", "reversed", "count_threshold")
QC_REASONS = ("insufficient_metadata", "insufficient_roi_channels")
MEASURED_REASONS = ("insufficient_clean_windows", "unresolvable_band_power")
COUNT_MINIMA = (10, 20)
REVERSAL_MARGIN_DB = 1.0
MATERIAL_EFFECT = 0.10
PAIR_METRICS = (
    "success",
    "success_without_nudge",
    "correct_plan_committed",
    "correct_decision_reached",
    "correct_decision_before_recovery",
)
EPISODE_COUNTS = PAIR_METRICS + (
    "submission_recorded",
    "unsupported_abstention",
    "false_abstention",
    "wrong_direction_submitted",
    "truncated",
)


def _close(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def load_cohort(public_root: Path, dataset: bytes, manifest: dict) -> dict[str, dict]:
    """Per task: lineage, pair type, required plan, recording digest and the reference outcome under that plan."""
    pairs = manifest["pairs"]
    lineage_of = {}
    for pair in pairs:
        if pair["pair_type"] not in PAIR_TYPES or len(pair["tasks"]) != 2 or len(set(pair["tasks"])) != 2:
            raise ValueError(f"malformed pair for lineage {pair.get('lineage')}")
        for task_id in pair["tasks"]:
            if task_id in lineage_of:
                raise ValueError(f"{task_id} belongs to more than one pair")
            lineage_of[task_id] = (pair["lineage"], pair["pair_type"])
    if len({pair["lineage"] for pair in pairs}) != len(pairs):
        raise ValueError("each lineage must contribute exactly one pair")
    cohort = {}
    for row in map(json.loads, dataset.decode().splitlines()):
        plan = VerifierSpec.model_validate_json(row["verifier_spec"]).required_plan
        case = load_public_case(public_root, row["task_id"])
        result = reference_result(case, load_signal(public_root, case), plan)
        lineage, pair_type = lineage_of.get(case.task_id, (None, None))
        cohort[case.task_id] = {
            "lineage": lineage,
            "pair_type": pair_type,
            "plan": plan,
            "recording": case.input_digest,
            "expected": result["reason"],
            "direction": result["direction"],
            "contrast": result["contrast_value"],
            "condition_values": result["condition_values"],
            "accepted": {label: c["n_accepted"] for label, c in result.get("conditions", {}).items()},
            "candidates": {label: c["n_candidates"] for label, c in result.get("conditions", {}).items()},
        }
    if cohort.keys() != lineage_of.keys():
        raise ValueError("the dataset and the pair manifest list different tasks")
    return cohort


def _plan_fields(plan: AnalysisPlan, *excluded: str) -> dict:
    return plan.model_dump(mode="json", exclude=set(excluded))


def pair_findings(tasks: tuple[dict, dict], pair_type: str, margin_db: float = REVERSAL_MARGIN_DB) -> list[str]:
    """Ways the two reference outcomes break the relation the pair type promises; empty when the pair is valid."""
    a, b = tasks
    findings = []
    if pair_type == "invariant":
        if _plan_fields(a["plan"], "condition_map") != _plan_fields(b["plan"], "condition_map"):
            findings.append("plans differ beyond the condition codes")
        if sorted(a["plan"].condition_map.values()) != sorted(b["plan"].condition_map.values()):
            findings.append("condition labels differ")
        if a["expected"] != b["expected"] or a["direction"] != b["direction"]:
            findings.append("reference outcomes differ")
        elif a["expected"] is None and not _close(a["contrast"], b["contrast"]):
            findings.append("reference contrasts differ")
    elif pair_type == "reversed":
        if _plan_fields(a["plan"], "contrast") != _plan_fields(b["plan"], "contrast"):
            findings.append("plans differ beyond the contrast order")
        if a["plan"].contrast != b["plan"].contrast[::-1]:
            findings.append("contrast order is not reversed")
        if a["expected"] is not None or b["expected"] is not None:
            findings.append("a reversed member abstains")
        elif not _close(a["contrast"], -b["contrast"]):
            findings.append("contrasts are not negatives of each other")
        elif min(abs(a["contrast"]), abs(b["contrast"])) < margin_db:
            findings.append(f"contrast is within {margin_db} dB of zero")
    elif pair_type == "count_threshold":
        low, high = sorted(tasks, key=lambda task: task["plan"].minimum_count)
        if (low["plan"].minimum_count, high["plan"].minimum_count) != COUNT_MINIMA:
            findings.append(f"minimum counts are not {COUNT_MINIMA}")
        if _plan_fields(low["plan"], "minimum_count") != _plan_fields(high["plan"], "minimum_count"):
            findings.append("plans differ beyond the minimum count")
        if low["expected"] is not None:
            findings.append("the lower minimum does not give an answer")
        if high["expected"] != "insufficient_clean_windows":
            findings.append("the higher minimum does not give a clean-window abstention")
        elif any(high["accepted"][label] < MIN_RETENTION * high["candidates"][label] for label in high["accepted"]):
            findings.append("retention below 50% contributes to the abstention")
    else:
        findings.append(f"unknown pair type {pair_type}")
    return findings


def audit_pairs(cohort: dict[str, dict], margin_db: float = REVERSAL_MARGIN_DB) -> dict:
    """Pair relations, pair-type balance and recording reuse across lineages."""
    members = defaultdict(list)
    for task_id in sorted(cohort):
        members[cohort[task_id]["lineage"]].append(cohort[task_id])
    findings = {}
    for lineage, tasks in sorted(members.items()):
        found = pair_findings(tuple(tasks), tasks[0]["pair_type"], margin_db)
        if found:
            findings[lineage] = found
    lineages_by_recording = defaultdict(set)
    for task in cohort.values():
        lineages_by_recording[task["recording"]].add(task["lineage"])
    shared = sorted(sorted(lineages) for lineages in lineages_by_recording.values() if len(lineages) > 1)
    reversed_margins = [
        min(abs(task["contrast"]) for task in tasks)
        for tasks in members.values()
        if tasks[0]["pair_type"] == "reversed" and all(task["contrast"] is not None for task in tasks)
    ]
    return {
        "lineages": len(members),
        "pair_types": dict(sorted(Counter(tasks[0]["pair_type"] for tasks in members.values()).items())),
        "recordings_shared_across_lineages": shared,
        "smallest_reversed_contrast_db": min(reversed_margins) if reversed_margins else None,
        "pair_findings": findings,
        "valid": not findings and not shared,
    }


def _calls(messages: list[dict]) -> list[tuple[int, str, dict, str | None]]:
    """(message index, tool name, arguments, reply) for each assistant tool call."""
    replies = {m.get("tool_call_id"): m["content"] for m in messages if m["role"] == "tool"}
    calls = []
    for index, message in enumerate(messages):
        for call in message.get("tool_calls") or []:
            arguments = call["function"]["arguments"]
            try:
                arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
            except json.JSONDecodeError:
                arguments = None
            calls.append(
                (
                    index,
                    call["function"]["name"],
                    arguments if isinstance(arguments, dict) else {},
                    replies.get(call["id"]),
                )
            )
    return calls


def _measurement_matches(output: dict, task: dict) -> bool:
    if task["expected"] is not None:
        return output.get("abstention_reason") == task["expected"]
    values = output.get("condition_values") or {}
    return (
        output.get("abstention_reason") is None
        and output.get("direction") == task["direction"]
        and _close(output.get("contrast_value"), task["contrast"])
        and values.keys() == task["condition_values"].keys()
        and all(_close(values[label], task["condition_values"][label]) for label in values)
    )


def _infrastructure_loss(row: dict) -> bool:
    return row.get("error") is not None or row.get("generation_error") is not None or not row.get("messages")


def decision_record(row: dict, task: dict) -> dict:
    """Whether the transcript reached the required plan and the reference outcome, before and after recovery,
    separately from what it submitted and how it was graded."""
    if _infrastructure_loss(row):
        return {"infrastructure_loss": True}
    if (row.get("info") or {}).get("eeg_contract_version") != CONTRACT_VERSION:
        raise ValueError(f"{row['id']}: the transfer study scores the {CONTRACT_VERSION} contract only")
    messages = row["messages"]
    nudge_at = next(
        (i for i, m in enumerate(messages) if m["role"] == "user" and m.get("content") == SUBMISSION_TEXT_NUDGE),
        None,
    )
    calls = _calls(messages)
    flags_supplied = _flags_supplied([({"function": {"name": name}}, reply) for _, name, _, reply in calls])
    required = task["plan"]
    plan_ids, plan_at, decision_at = set(), None, None
    abstention_receipts = {}
    submissions = []
    for index, name, arguments, reply in calls:
        if name == "submit_result":
            submissions.append((arguments.get("submission"), reply))
        if _refused(reply):
            continue
        output = json.loads(reply)
        if name in ("summarize_qc", "compute_spectrum") and output.get("abstention_reason") is not None:
            receipt = output.get("qc_id" if name == "summarize_qc" else "receipt_id")
            abstention_receipts[receipt] = output["abstention_reason"]
        if name == "commit_plan":
            plan = _plan(arguments, CONTRACT_VERSION)
            if plan is not None and not _wrong_fields(plan, required, flags_supplied):
                plan_ids.add(output.get("plan_id"))
                plan_at = index if plan_at is None else plan_at
        elif name == "compute_spectrum" and arguments.get("plan_id") in plan_ids:
            if _measurement_matches(output, task):
                decision_at = index if decision_at is None else decision_at
        elif (
            name == "summarize_qc"
            and task["expected"] in QC_REASONS
            and (
                output.get("abstention_reason") == task["expected"]
                and arguments.get("roi_profile") == required.roi_profile
                and (not flags_supplied or arguments.get("apply_supplied_flags") == required.apply_supplied_flags)
            )
        ):
            decision_at = index if decision_at is None else decision_at
    recorded = next((s for s, reply in submissions if not _refused(reply)), None)
    final = recorded if recorded is not None else (submissions[-1][0] if submissions else None)
    final = final if isinstance(final, dict) else {}
    abstained = final.get("status") == "abstain"
    success = bool(row["success"])
    nudged = bool(row["info"].get("eeg_submission_nudged"))
    return {
        "infrastructure_loss": False,
        "success": success,
        "success_without_nudge": success and not nudged,
        "correct_plan_committed": plan_at is not None,
        "correct_decision_reached": decision_at is not None,
        "correct_decision_before_recovery": decision_at is not None and (nudge_at is None or decision_at < nudge_at),
        "submission_recorded": recorded is not None,
        "unsupported_abstention": abstained
        and not (
            final.get("abstention_reason") == task["expected"]
            and abstention_receipts.get(final.get("receipt_id")) == task["expected"]
        ),
        "false_abstention": abstained and task["expected"] is None,
        "wrong_direction_submitted": recorded is not None
        and task["expected"] is None
        and recorded.get("status") == "ok"
        and recorded.get("direction") != task["direction"],
        "truncated": bool(
            row.get("truncated")
            or (row.get("stats") or {}).get("length_capped")
            or row["info"].get("output_budget_exhausted")
        ),
    }


def read_archive(payload: bytes) -> tuple[dict, list[dict]]:
    """The meta header and episode rows of one native trajectory export (gzip or plain JSONL)."""
    text = (gzip.decompress(payload) if payload[:2] == b"\x1f\x8b" else payload).decode()
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    meta = next((row for row in rows if row.get("type") == "meta"), None)
    if meta is None:
        raise ValueError("trajectory export has no meta header")
    return meta, [row for row in rows if row.get("type") == "episode"]


def _settings(meta: dict) -> dict:
    rollout = {key: value for key, value in (meta.get("rollout") or {}).items() if key != "model_name"}
    environment = {key: value for key, value in (meta.get("env_kwargs") or {}).items() if key != "system_prompt"}
    if meta.get(CHECKLIST_META_KEY) == checklist_provenance() and environment.get("checklist_control") is True:
        del environment["checklist_control"]
    return {
        "rollout": rollout,
        "environment": environment,
        **{key: meta.get(key) for key in ("env_type", "tools", "split", "max_turns", "num_samples")},
    }


def score_repetition(payload: bytes, cohort: dict[str, dict]) -> tuple[dict, dict[str, dict]]:
    """Decision records for one arm's repetition; every scheduled task appears exactly once."""
    meta, rows = read_archive(payload)
    ids = Counter(row["id"] for row in rows)
    if set(ids) != set(cohort) or any(count != 1 for count in ids.values()):
        raise ValueError("a repetition must hold one episode for every scheduled task")
    return meta, {row["id"]: decision_record(row, cohort[row["id"]]) for row in rows}


def _count(records: list[dict]) -> dict:
    scored = [r for r in records if not r["infrastructure_loss"]]
    return {
        "scheduled": len(records),
        "infrastructure_losses": len(records) - len(scored),
        **{metric: sum(r[metric] for r in scored) for metric in EPISODE_COUNTS},
    }


def pair_outcomes(repetition: dict[str, dict], cohort: dict[str, dict]) -> dict[str, dict]:
    """Per lineage: None for an infrastructure loss, else whether both members met each pair metric."""
    members = defaultdict(list)
    for task_id, record in repetition.items():
        members[cohort[task_id]["lineage"]].append(record)
    return {
        lineage: None
        if any(r["infrastructure_loss"] for r in records)
        else {metric: all(r[metric] for r in records) for metric in PAIR_METRICS}
        for lineage, records in members.items()
    }


def _interval(draws: np.ndarray) -> list[float]:
    tail = (1 - CONFIDENCE) / 2
    return [float(np.quantile(draws, tail)), float(np.quantile(draws, 1 - tail))]


def lineage_difference(
    differences: dict[str, float], strata: dict[str, str], seed: int = 0, draws: int = BOOTSTRAP_DRAWS
) -> dict:
    """Mean lineage difference with a percentile bootstrap that resamples whole lineages within each pair type."""
    lineages = sorted(differences)
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for lineage in lineages:
        groups[strata[lineage]].append(differences[lineage])
    totals = np.zeros(draws)
    for stratum in sorted(groups):
        values = np.array(groups[stratum])
        totals += values[rng.integers(0, len(values), size=(draws, len(values)))].sum(axis=1)
    gains = sum(differences[lineage] > 0 for lineage in lineages)
    losses = sum(differences[lineage] < 0 for lineage in lineages)
    return {
        "lineages": len(lineages),
        "mean_difference": float(np.mean([differences[lineage] for lineage in lineages])),
        "lineage_bootstrap_interval": _interval(totals / len(lineages)),
        "lineages_gained": gains,
        "lineages_lost": losses,
        "exact_sign_test_p": exact_sign_test(gains, losses),
        "bootstrap": {"draws": draws, "seed": seed, "confidence": CONFIDENCE, "strata": "pair_type"},
    }


def interpretation(success: dict, decision: dict, material: float = MATERIAL_EFFECT) -> str:
    """The fixed reading of the primary and decision intervals."""
    success_low, success_high = success["lineage_bootstrap_interval"]
    decision_low, _ = decision["lineage_bootstrap_interval"]
    if decision_low > 0 and success_low > 0:
        return "pair_success_and_decision_gain"
    if success_low > 0:
        return "pair_success_gain_without_decision_gain"
    if decision_low > 0:
        return "decision_gain_without_pair_success_gain"
    if success_high < 0:
        return "pair_success_loss"
    if success_low <= 0 <= success_high and success_high >= material:
        return "cannot_distinguish_zero_from_material_gain"
    return "no_material_gain"


def _lineage_means(repetitions: list[dict[str, dict]], metric: str) -> dict[str, float]:
    lineages = repetitions[0].keys()
    return {lineage: float(np.mean([rep[lineage][metric] for rep in repetitions])) for lineage in lineages}


def compare(
    arms: dict[str, list[bytes]], cohort: dict[str, dict], seed: int = 0, draws: int = BOOTSTRAP_DRAWS
) -> dict:
    """Episode and pair counts per arm, and every later arm's lineage-paired differences against the first."""
    if not arms:
        raise ValueError("provide at least one arm")
    strata = {task["lineage"]: task["pair_type"] for task in cohort.values()}
    report = {"lineages": len(strata), "arms": {}, "comparisons": {}}
    baseline_label, baseline_pairs, baseline_settings, baseline_seeds = None, None, None, None
    for label, payloads in arms.items():
        reps, pairs, prompts, seeds = [], [], set(), []
        for payload in payloads:
            meta, records = score_repetition(payload, cohort)
            settings = _settings(meta)
            if baseline_settings is None:
                baseline_settings = settings
            elif settings != baseline_settings:
                raise ValueError(f"{label} uses different rollout, environment, tool, split or turn settings")
            prompts.add(meta.get("system_prompt"))
            seeds.append(meta.get("eeg_sampling_seed"))
            reps.append(records)
            pairs.append(pair_outcomes(records, cohort))
        if len({seed for seed in seeds if seed is not None}) < sum(seed is not None for seed in seeds):
            raise ValueError(f"{label} repeats a sampling seed across its repetitions")
        ordered = sorted(seeds, key=repr)
        if baseline_seeds is None:
            baseline_seeds = ordered
        elif ordered != baseline_seeds:
            raise ValueError(f"{label} repetitions use sampling seeds {ordered}, not the baseline's {baseline_seeds}")
        episodes = [r for rep in reps for r in rep.values()]
        report["arms"][label] = {
            "repetitions": len(reps),
            "sampling_seeds": ordered,
            "archive_sha256": [_sha256(payload) for payload in payloads],
            "system_prompt_sha256": sorted(_sha256((p or "").encode()) for p in prompts),
            "episodes": _count(episodes),
            "episodes_by_pair_type": {
                pair_type: _count([r for rep in reps for t, r in rep.items() if cohort[t]["pair_type"] == pair_type])
                for pair_type in PAIR_TYPES
            },
            "pairs": [
                {
                    "infrastructure_losses": sum(p is None for p in rep.values()),
                    **{metric: sum(bool(p and p[metric]) for p in rep.values()) for metric in PAIR_METRICS},
                }
                for rep in pairs
            ],
        }
        if baseline_pairs is None:
            baseline_label, baseline_pairs = label, pairs
            continue
        comparison = report["comparisons"][label] = {"baseline": baseline_label}
        if any(p is None for rep in baseline_pairs + pairs for p in rep.values()):
            comparison["status"] = "infrastructure_losses"
            continue
        comparison["status"] = "complete"
        for metric in PAIR_METRICS:
            base, trained = _lineage_means(baseline_pairs, metric), _lineage_means(pairs, metric)
            comparison[metric] = lineage_difference(
                {lineage: trained[lineage] - base[lineage] for lineage in base}, strata, seed, draws
            )
        comparison["interpretation"] = interpretation(comparison["success"], comparison["correct_decision_reached"])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Pair manifest JSON with a 'pairs' list")
    parser.add_argument("--dataset", type=Path, required=True, help="Frozen development JSONL with verifier specs")
    parser.add_argument("--public-root", type=Path, required=True)
    parser.add_argument(
        "--arm",
        action="append",
        nargs="+",
        metavar=("LABEL", "TRAJECTORIES"),
        default=[],
        help="Arm label then one trajectory export per repetition; the first arm is the baseline",
    )
    parser.add_argument("--audit-only", action="store_true", help="Check the pair relations without trajectories")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest_bytes, dataset = args.manifest.read_bytes(), args.dataset.read_bytes()
    cohort = load_cohort(args.public_root, dataset, json.loads(manifest_bytes))
    report = {
        "manifest_sha256": _sha256(manifest_bytes),
        "dataset_sha256": _sha256(dataset),
        "pair_audit": audit_pairs(cohort),
    }
    if not args.audit_only:
        arms = {}
        for label, *paths in args.arm:
            if label in arms or not paths:
                parser.error(f"arm {label} is duplicated or has no trajectories")
            arms[label] = [Path(path).read_bytes() for path in paths]
        report["comparison"] = compare(arms, cohort, args.seed)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
