"""Separate plan selection, contrast arithmetic, and submission in native pilot reports."""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import AnalysisPlan, PublicCase, SpectralMinimum, VerifierSpec
from projects.eeg.contracts.spectral_tools import SpectralContractVersion, parse_tool_plan
from projects.eeg.grading.replay import flags_match_for_grading
from projects.eeg.halo.compare import compare_pilot
from projects.eeg.halo.native_artifacts import verify_native_artifacts


def _object(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def _tool_attempts(messages):
    """Pair responses by call ID within the assistant turn that issued the call."""
    attempts = []
    pending = {}
    for message in messages:
        if message["role"] == "assistant":
            pending = {}
            for call in message.get("tool_calls") or []:
                call_id = call["id"]
                if call_id in pending:
                    raise ValueError("duplicate tool call ID in one native turn")
                pending[call_id] = len(attempts)
                fn = call["function"]
                attempts.append((fn["name"], _object(fn["arguments"]), {}))
        elif message["role"] == "tool" and message.get("tool_call_id") in pending:
            index = pending.pop(message["tool_call_id"])
            name, arguments, _ = attempts[index]
            if message.get("name") != name:
                raise ValueError("native tool response name differs from the call")
            attempts[index] = (name, arguments, _object(message.get("content")))
    return attempts


def _plan_mismatches(attempt, required, case, version):
    try:
        plan = parse_tool_plan(attempt, version)
    except ValueError:
        return None
    mismatches = []
    for field in AnalysisPlan.model_fields:
        actual, expected = getattr(plan, field), getattr(required, field)
        matches = (
            flags_match_for_grading(case, actual, expected, version)
            if field == "apply_supplied_flags"
            else (actual == expected)
        )
        if not matches:
            mismatches.append(field)
    return mismatches


def _attempted_minimum(plan, version):
    fields = _object(plan)
    if version == "v4":
        try:
            return SpectralMinimum.model_validate(fields.get("minimum")).window_count()
        except ValueError:
            return None
    count = fields.get("minimum_count")
    return count if type(count) is int else None


def _arithmetic(submission, measurement, order):
    values = measurement.get("condition_values")
    if submission.get("status") != "ok" or not values:
        return None, None
    first, second = order
    expected = 10 * math.log10(values[first] / values[second])
    direction = "first_higher" if expected > 0.1 else "second_higher" if expected < -0.1 else "within_resolution"
    observed = submission.get("contrast_value")
    accurate = type(observed) in (float, int) and math.isclose(observed, expected, abs_tol=0.001, rel_tol=0)
    return accurate, submission.get("direction") == direction


def diagnose_episode(
    messages: list[dict], case: PublicCase, required: AnalysisPlan, version: SpectralContractVersion
) -> dict:
    """Use recorded receipts to isolate numerical errors from planning and submission failures."""
    attempts = _tool_attempts(messages)
    plans = [(args.get("plan"), out) for name, args, out in attempts if name == "commit_plan"]
    committed = [plan for plan, out in plans if out.get("plan_id")]
    submissions = [(args.get("submission"), out) for name, args, out in attempts if name == "submit_result"]
    recorded = [sub for sub, out in submissions if out.get("recorded") is True]
    if len(committed) > 1 or len(recorded) > 1:
        raise ValueError("multiple accepted plans or submissions in one native episode")
    first_mismatches = _plan_mismatches(plans[0][0], required, case, version) if plans else None
    committed_mismatches = _plan_mismatches(committed[0], required, case, version) if committed else None
    contrast_correct, direction_correct = None, None
    if committed_mismatches == [] and recorded:
        submission = _object(recorded[0])
        measurements = {
            result["receipt_id"]: result
            for name, _, result in attempts
            if name == "compute_spectrum" and "receipt_id" in result
        }
        contrast_correct, direction_correct = _arithmetic(
            submission, measurements.get(submission.get("receipt_id"), {}), required.contrast
        )
    return {
        "plan_attempted": bool(plans),
        "first_plan_mismatches": first_mismatches,
        "committed_plan_mismatches": committed_mismatches,
        "required_minimum_count": required.minimum_count,
        "first_plan_minimum_count": _attempted_minimum(plans[0][0], version) if plans else None,
        "committed_plan_minimum_count": _attempted_minimum(committed[0], version) if committed else None,
        "submission_attempted": bool(submissions),
        "submission_recorded": bool(recorded),
        "contrast_within_tolerance": contrast_correct,
        "direction_correct": direction_correct,
    }


def require_matched_runs(prior_freeze: dict, current_freeze: dict, prior_meta: dict, current_meta: dict) -> None:
    """Verify input identity and logged policy settings before pairing contracts."""
    if any(prior_freeze[key] != current_freeze[key] for key in ("dataset_sha256", "inputs")):
        raise ValueError("matched native runs must use identical frozen inputs")
    if any(prior_meta[key] != current_meta[key] for key in ("model", "num_samples", "max_turns", "rollout")):
        raise ValueError("matched native runs must use identical model alias, decoding and budgets")


def _summarize(rows):
    return {
        "cases": len(rows),
        "solved": sum(row["success"] is True for row in rows),
        "infrastructure_losses": sum(row["success"] is None for row in rows),
        "plan_attempted": sum(row["plan_attempted"] for row in rows),
        "first_plan_parsed": sum(row["first_plan_mismatches"] is not None for row in rows),
        "first_plan_mismatches": dict(Counter(field for row in rows for field in row["first_plan_mismatches"] or [])),
        "first_plan_minimum_required_to_observed": dict(
            Counter(
                f"{row['required_minimum_count']}->{row['first_plan_minimum_count']}"
                for row in rows
                if row["first_plan_minimum_count"] is not None
            )
        ),
        "first_plan_missing_integer_minimum": sum(
            row["plan_attempted"] and row["first_plan_minimum_count"] is None for row in rows
        ),
        "plan_committed": sum(row["committed_plan_mismatches"] is not None for row in rows),
        "correct_committed_plan": sum(row["committed_plan_mismatches"] == [] for row in rows),
        "submission_attempted": sum(row["submission_attempted"] for row in rows),
        "submission_recorded": sum(row["submission_recorded"] for row in rows),
        "arithmetic_comparable": sum(row["contrast_within_tolerance"] is not None for row in rows),
        "contrast_within_tolerance": sum(row["contrast_within_tolerance"] is True for row in rows),
        "direction_correct": sum(row["direction_correct"] is True for row in rows),
    }


def _cohort_rows(freeze, dataset, base, trajectories, public_root, styles):
    verified = verify_native_artifacts(freeze, dataset, base, trajectories)
    version = freeze.get("contract_version", "v0")
    rows = []
    groups = defaultdict(list)
    for raw, identity, item in zip(dataset.splitlines(), freeze["inputs"], base, strict=True):
        task = json.loads(raw)
        task_id = task["task_id"]
        case = load_public_case(public_root, task_id)
        case_bytes = (public_root / task_id / "case.json").read_bytes()
        if (
            hashlib.sha256(case_bytes).hexdigest() != identity["case_sha256"]
            or case.input_digest != identity["signal_sha256"]
        ):
            raise ValueError(f"public case differs from the freeze for {task_id}")
        verifier = VerifierSpec.model_validate_json(task["verifier_spec"])
        sample = item["samples"][0]
        trajectory = sample.get("trajectory") or {}
        row = {
            "task_id": task_id,
            "success": sample.get("success"),
            "grade_reason": trajectory.get("info", {}).get("eeg_grade_reason"),
            **diagnose_episode(trajectory.get("messages") or [], case, verifier.required_plan, version),
        }
        rows.append(row)
        if styles is not None:
            groups[styles[task_id]].append(row)
    return {
        "native_artifacts": verified,
        "metrics": _summarize(rows),
        "by_goal_style": {style: _summarize(group) for style, group in sorted(groups.items())},
        "episodes": rows,
    }


def summarize_minimum_pairs(pairs, freeze, dataset, collection, native, scripted):
    """Compare both members of each verified minimum-count pair."""
    identities = {row["task_id"]: row for row in freeze["inputs"]}
    verifiers = {
        row["task_id"]: VerifierSpec.model_validate_json(row["verifier_spec"])
        for row in map(json.loads, dataset.splitlines())
    }
    metadata = {row["task_id"]: row for row in collection["tasks"]}
    native_by_id = {row["task_id"]: row for row in native}
    scripted_by_id = {row["task_id"]: row for row in scripted}
    groups = defaultdict(list)
    seen_ids, seen_members, paired_tasks = set(), set(), set()
    for pair in pairs:
        pair_id = pair["pair_id"]
        task_ids = pair["task_ids"]
        member_ids = frozenset(task_ids)
        if pair_id in seen_ids or member_ids in seen_members or len(member_ids) != 2 or len(task_ids) != 2:
            raise ValueError(f"duplicate pair or invalid members in {pair_id}")
        seen_ids.add(pair_id)
        seen_members.add(member_ids)
        paired_tasks.update(task_ids)
        members = [metadata[task_id] for task_id in task_ids]
        if any(member["split"] != "development" for member in members) or (
            members[0]["lineage_id"] != members[1]["lineage_id"]
        ):
            raise ValueError(f"pair crosses development lineages in {pair_id}")
        plans = [verifiers[task_id].required_plan for task_id in task_ids]
        for task_id, plan, member in zip(task_ids, plans, members, strict=True):
            identity = identities[task_id]
            if (
                identity["signal_sha256"] != pair["input_digest"]
                or identity["case_sha256"] != pair["case_sha256"][task_id]
                or plan != AnalysisPlan.model_validate(pair["required_plans"][task_id])
                or member["intended_outcome"] != pair["expected_outcomes"][task_id]
            ):
                raise ValueError(f"pair manifest differs from frozen inputs for {task_id}")
        first, second = plans
        if first.model_dump(exclude={"minimum_count"}) != second.model_dump(exclude={"minimum_count"}):
            raise ValueError(f"non-minimum plan fields differ in {pair_id}")
        same_outcome = members[0]["intended_outcome"] == members[1]["intended_outcome"]
        if first.minimum_count == second.minimum_count:
            if not same_outcome:
                raise ValueError(f"equivalent plans have different expected outcomes in {pair_id}")
            relation = "same_plan_same_outcome"
        else:
            relation = "minimum_only_outcome_same" if same_outcome else "minimum_only_outcome_changes"
        if pair["relation"] != relation:
            raise ValueError(f"pair relation differs from frozen inputs for {pair_id}")
        episodes = [native_by_id[task_id] for task_id in task_ids]
        groups[relation].append(
            {
                "pair_id": pair_id,
                "kind": pair["kind"],
                "task_ids": task_ids,
                "required_minimum_counts": [plan.minimum_count for plan in plans],
                "expected_outcomes": [member["intended_outcome"] for member in members],
                "first_plan_minimum_counts": [row["first_plan_minimum_count"] for row in episodes],
                "committed_plan_minimum_counts": [row["committed_plan_minimum_count"] for row in episodes],
                "first_plan_minimum_correct": [
                    None if (count := row["first_plan_minimum_count"]) is None else count == plan.minimum_count
                    for row, plan in zip(episodes, plans, strict=True)
                ],
                "native_success": [row["success"] for row in episodes],
                "scripted_success": [scripted_by_id[task_id]["success"] for task_id in task_ids],
            }
        )
    if not pairs or paired_tasks != set(identities):
        raise ValueError("pairs do not cover the supplemental freeze")
    return {
        relation: {
            "pairs": len(rows),
            "both_first_plan_minimum_correct": sum(row["first_plan_minimum_correct"] == [True, True] for row in rows),
            "both_native_solved": sum(row["native_success"] == [True, True] for row in rows),
            "both_scripted_solved": sum(row["scripted_success"] == [True, True] for row in rows),
            "details": rows,
        }
        for relation, rows in sorted(groups.items())
    }


def _read(path):
    raw = path.read_bytes()
    return gzip.decompress(raw) if path.suffix == ".gz" else raw


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze", "scripted", "base", "dataset", "trajectories", "public-root", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("prior-freeze", "prior-base", "prior-trajectories", "collection-manifest", "minimum-pairs"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args(argv)
    prior = (args.prior_freeze, args.prior_base, args.prior_trajectories)
    if any(prior) and not all(prior):
        parser.error("the three --prior inputs must be supplied together")
    if args.minimum_pairs and not args.collection_manifest:
        parser.error("--minimum-pairs requires --collection-manifest")
    paths = {key: getattr(args, key) for key in ("freeze", "scripted", "base", "dataset", "trajectories")}
    if all(prior):
        paths.update(prior_freeze=prior[0], prior_base=prior[1], prior_trajectories=prior[2])
    if args.collection_manifest:
        paths["collection_manifest"] = args.collection_manifest
    if args.minimum_pairs:
        paths["minimum_pairs"] = args.minimum_pairs
    inputs = {key: _read(path) for key, path in paths.items()}
    freeze, scripted, base = (json.loads(inputs[key]) for key in ("freeze", "scripted", "base"))
    dataset, trajectories = inputs["dataset"], inputs["trajectories"]
    collection, styles = None, None
    if args.collection_manifest:
        manifest = inputs["collection_manifest"]
        if hashlib.sha256(manifest).hexdigest() != freeze["collection_sha256"]:
            raise ValueError("collection manifest differs from the frozen source")
        collection = json.loads(manifest)
        styles = {row["task_id"]: row["goal_family"] for row in collection["tasks"] if row["split"] == "development"}
    current = _cohort_rows(freeze, dataset, base, trajectories, args.public_root, styles)
    report = {"current": current, "versus_scripted": compare_pilot(freeze, scripted, base)}
    if collection is not None and args.minimum_pairs:
        report["minimum_pairs"] = summarize_minimum_pairs(
            json.loads(inputs["minimum_pairs"])["pairs"],
            freeze,
            dataset,
            collection,
            current["episodes"],
            scripted["results"],
        )
    if all(prior):
        old_freeze, old_base = (json.loads(inputs[key]) for key in ("prior_freeze", "prior_base"))
        old_trajectories = inputs["prior_trajectories"]
        require_matched_runs(
            old_freeze, freeze, json.loads(old_trajectories.splitlines()[0]), json.loads(trajectories.splitlines()[0])
        )
        previous = _cohort_rows(old_freeze, dataset, old_base, old_trajectories, args.public_root, styles)
        transitions = Counter(
            f"{old['success']}->{new['success']}"
            for old, new in zip(previous["episodes"], current["episodes"], strict=True)
        )
        report.update(prior=previous, verdict_transitions=dict(transitions))
    report["report_inputs_sha256"] = {key: hashlib.sha256(raw).hexdigest() for key, raw in inputs.items()}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
