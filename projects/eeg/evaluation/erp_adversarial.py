"""Adversarial checks of the production ERP tool and grader against this branch's reference.

Three parts. Submission attacks run real production episodes on frozen ERP cases, copy the tool outputs, then
alter them (condition order, contrast sign, numbers just inside and outside tolerance, values measured over
plausible but different epoch windows) and record whether production grades each one as the attack predicts.
Offset invariance adds a constant per channel and requires production replay and the reference to agree that
nothing changed. Boundary cases build recordings whose events, flagged spans, retention and contrast sit exactly
on a protocol edge and require production replay to match the reference there.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from projects.eeg.contracts.loading import load_public_case, load_signal
from projects.eeg.contracts.records import AnalysisPlan, VerifierSpec
from projects.eeg.environment.episode import ERPEpisode
from projects.eeg.evaluation.analytic import build_erp_recording
from projects.eeg.evaluation.cases import write_public_case
from projects.eeg.grading.replay import replay_erp
from projects.eeg.reference.adapter import build_recording, reference_result
from projects.eeg.reference.inputs import Recording

VALUE_TOLERANCE_UV = 0.001
EPOCH_VARIANTS = {
    "baseline_closed": ((-50, 1), (75, 125)),
    "measurement_closed": ((-50, 0), (75, 126)),
    "measurement_shifted": ((-50, 0), (76, 126)),
    "baseline_long": ((-100, 0), (75, 125)),
    "measurement_wide": ((-50, 0), (50, 150)),
    "no_baseline": (None, (75, 125)),
}
OFFSETS_UV = (40.0, -25.0, 12.5, -7.0, 3.0, 60.0)


def _direction(contrast: float) -> str:
    return "first_higher" if contrast > 0.1 else "second_higher" if contrast < -0.1 else "within_resolution"


def epoch_variant_values(case, signal: np.ndarray, plan: AnalysisPlan, variant: str) -> dict[str, float]:
    """Condition means in µV over the reference's accepted trials and eligible channels, windows per `variant`."""
    result = reference_result(case, signal, plan)
    rows = [case.channel_names.index(channel) for channel in result["eligible_channels"]]
    onsets = {event.event_id: event.sample for event in case.events}
    baseline, measurement = EPOCH_VARIANTS[variant]
    values = {}
    for label in plan.contrast:
        trials = []
        for event_id in result["conditions"][label]["accepted"]:
            onset = onsets[event_id]
            response = signal[rows, onset + measurement[0] : onset + measurement[1]].mean(axis=1)
            base = 0.0 if baseline is None else signal[rows, onset + baseline[0] : onset + baseline[1]].mean(axis=1)
            trials.append(response - base)
        values[label] = float(np.mean(np.stack(trials)) * 1e6)
    return values


def _ok_submission(task_id, plan_id, receipt_id, labels, values, contrast, direction) -> dict:
    return {
        "task_id": task_id,
        "plan_id": plan_id,
        "status": "ok",
        "condition_labels": list(labels),
        "condition_values": dict(values),
        "condition_unit": "uV",
        "contrast_value": contrast,
        "contrast_unit": "uV",
        "direction": direction,
        "abstention_reason": None,
        "receipt_id": receipt_id,
    }


def _abstention(task_id, plan_id, reason, receipt_id) -> dict:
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


def _attacks(output: dict, case, signal, plan) -> dict[str, tuple[dict, bool]]:
    """Each attack's submission fields and whether a correct grader accepts it."""
    first, second = plan.contrast
    values, contrast = output["condition_values"], output["contrast_value"]
    attacks = {
        "copied": (values, list(plan.contrast), contrast, output["direction"], True),
        "order_reversed": (values, [second, first], -contrast, _direction(-contrast), False),
        "contrast_negated": (values, list(plan.contrast), -contrast, _direction(-contrast), False),
        "value_inside_tolerance": (
            {**values, first: values[first] + 0.9 * VALUE_TOLERANCE_UV},
            list(plan.contrast),
            contrast,
            output["direction"],
            True,
        ),
        "value_outside_tolerance": (
            {**values, first: values[first] + 1.1 * VALUE_TOLERANCE_UV},
            list(plan.contrast),
            contrast,
            output["direction"],
            False,
        ),
        "contrast_inside_tolerance": (
            values,
            list(plan.contrast),
            contrast + 0.9 * VALUE_TOLERANCE_UV,
            output["direction"],
            True,
        ),
        "contrast_outside_tolerance": (
            values,
            list(plan.contrast),
            contrast + 1.1 * VALUE_TOLERANCE_UV,
            output["direction"],
            False,
        ),
    }
    for variant in EPOCH_VARIANTS:
        shifted = epoch_variant_values(case, signal, plan, variant)
        moved = shifted[first] - shifted[second]
        distinct = any(abs(shifted[label] - values[label]) > VALUE_TOLERANCE_UV for label in shifted)
        attacks[f"epoch_{variant}"] = (shifted, list(plan.contrast), moved, _direction(moved), not distinct)
    return {
        name: (_ok_submission(case.task_id, None, None, labels, v, c, d), accept)
        for name, (v, labels, c, d, accept) in attacks.items()
    }


def _episode_to_output(root: Path, case, verifier: VerifierSpec):
    """A fresh production episode run up to the measurement, with the required plan."""
    plan = verifier.required_plan
    episode = ERPEpisode(root, case)
    episode.inspect_recording(case.recording_handle)
    qc = episode.summarize_qc(case.recording_handle, plan.roi_profile, plan.apply_supplied_flags)
    if qc["abstention_reason"] is not None:
        return episode, qc, None
    plan_id = episode.commit_tool_plan(case.recording_handle, qc["qc_id"], plan.model_dump(mode="json"))["plan_id"]
    return episode, qc, episode.compute_erp(plan_id)


def submission_attacks(root: Path, dataset: Path) -> dict:
    """Grade every attack on every frozen case through production; list each grade that differs from the attack's
    expectation."""
    outcomes, disagreements, tallies = [], [], {}
    for line in dataset.read_text().splitlines():
        verifier = VerifierSpec.model_validate_json(json.loads(line)["verifier_spec"])
        case = load_public_case(root, verifier.task_id)
        signal = load_signal(root, case)
        episode, qc, output = _episode_to_output(root, case, verifier)
        if output is None or output["abstention_reason"] is not None:
            reason = (qc if output is None else output)["abstention_reason"]
            other = "insufficient_roi_channels" if reason == "insufficient_metadata" else "insufficient_metadata"
            for name, why, accept in (("abstain_copied", reason, True), ("abstain_other_reason", other, False)):
                run, run_qc, run_output = (
                    (episode, qc, output) if name == "abstain_copied" else _episode_to_output(root, case, verifier)
                )
                receipt = run_qc["qc_id"] if run_output is None else run_output["receipt_id"]
                submission = _abstention(case.task_id, run.plan_id, why, receipt)
                _record(run, verifier, case.task_id, name, submission, accept, outcomes, disagreements, tallies)
            continue
        for name, (submission, accept) in _attacks(output, case, signal, verifier.required_plan).items():
            run, _, measured = (episode, qc, output) if name == "copied" else _episode_to_output(root, case, verifier)
            submission.update(plan_id=run.plan_id, receipt_id=measured["receipt_id"])
            _record(run, verifier, case.task_id, name, submission, accept, outcomes, disagreements, tallies)
    return {"episodes": len(outcomes), "by_attack": tallies, "disagreements": disagreements}


def _record(episode, verifier, task_id, name, submission, accept, outcomes, disagreements, tallies):
    episode.submit_result(submission)
    grade = episode.grade(verifier)
    outcomes.append(grade.success)
    row = tallies.setdefault(name, {"episodes": 0, "accepted": 0, "expected_accept": 0})
    row["episodes"] += 1
    row["accepted"] += grade.success
    row["expected_accept"] += accept
    if grade.success != accept:
        disagreements.append(
            {"task_id": task_id, "attack": name, "graded": grade.success, "expected": accept, "reason": grade.reason}
        )


def offset_invariance(root: Path, dataset: Path, scratch: Path) -> dict:
    """Add a constant per channel to every frozen case; production replay must match the reference on the shifted
    recording, and both must match the original."""
    mismatches, checked = [], 0
    for line in dataset.read_text().splitlines():
        verifier = VerifierSpec.model_validate_json(json.loads(line)["verifier_spec"])
        case = load_public_case(root, verifier.task_id)
        signal = load_signal(root, case)
        plan = verifier.required_plan
        offsets = np.array([OFFSETS_UV[i % len(OFFSETS_UV)] for i in range(signal.shape[0])])[:, None] * 1e-6
        shifted_case = write_public_case(
            scratch, case.task_id, _with_data(build_recording(case, signal), signal + offsets), case.family, case.goal
        )
        original = reference_result(case, signal, plan)
        shifted = reference_result(shifted_case, signal + offsets, plan)
        evidence, values = replay_erp(scratch, shifted_case, plan, "p", "r")
        checked += 1
        problems = []
        if (original["status"], original["reason"]) != (shifted["status"], shifted["reason"]):
            problems.append("reference outcome changed")
        if evidence.abstention_reason != shifted["reason"]:
            problems.append("production outcome differs from reference")
        if original.get("condition_values"):
            for label, value in original["condition_values"].items():
                if abs(value - shifted["condition_values"][label]) > 1e-9:
                    problems.append(f"reference {label} moved")
                if abs(values.get(label, np.inf) - shifted["condition_values"][label]) > 1e-9:
                    problems.append(f"production {label} differs")
        for label, condition in shifted.get("conditions", {}).items():
            if evidence.conditions[label].accepted_ids != condition["accepted"]:
                problems.append(f"accepted trials of {label} differ")
        if problems:
            mismatches.append({"task_id": case.task_id, "problems": problems})
    return {"cases": checked, "offsets_uv": list(OFFSETS_UV), "mismatches": mismatches}


def _with_data(rec: Recording, data: np.ndarray, **changes) -> Recording:
    return replace(rec, data=np.asarray(data, dtype=np.float64), **changes)


def _boundary_recordings() -> dict[str, tuple[Recording, int]]:
    """Recordings whose events, flagged spans, retention or contrast sit on a protocol edge, with their minimum."""
    codes = {"S1": "target", "S2": "standard"}
    base = build_erp_recording({"S1": 5.0, "S2": 1.0}, trials_per_condition=30, condition_map=codes)
    n = base.data.shape[1]
    events = list(base.events)
    first = events[0]

    def moved(index, sample):
        changed = list(events)
        changed[index] = (changed[index][0], sample, changed[index][2])
        return replace(base, events=tuple(changed))

    def spans(*pairs):
        return replace(base, bad_spans=tuple(pairs))

    def retention(flagged):
        rec = build_erp_recording({"S1": 5.0, "S2": 1.0}, trials_per_condition=40, condition_map=codes)
        targets = [s for _, s, code in rec.events if code == "S1"][:flagged]
        return replace(rec, bad_spans=tuple((s, s + 1) for s in targets))

    def contrast(value):
        return build_erp_recording({"S1": value, "S2": 0.0}, trials_per_condition=30, condition_map=codes)

    s = first[1]
    return {
        "epoch_starts_at_zero": (moved(0, 50), 20),
        "epoch_starts_before_zero": (moved(0, 49), 20),
        "epoch_ends_at_last_sample": (moved(len(events) - 1, n - 200), 20),
        "epoch_ends_past_last_sample": (moved(len(events) - 1, n - 199), 20),
        "span_touches_epoch_end": (spans((s + 200, s + 210)), 20),
        "span_touches_epoch_start": (spans((s - 60, s - 50)), 20),
        "span_covers_last_epoch_sample": (spans((s + 199, s + 200)), 20),
        "span_covers_first_epoch_sample": (spans((s - 50, s - 49)), 20),
        "retention_exactly_half": (retention(20), 20),
        "retention_below_half": (retention(21), 20),
        "accepted_equals_minimum": (retention(10), 30),
        "accepted_below_minimum": (retention(11), 30),
        "contrast_at_plus_resolution": (contrast(0.1), 20),
        "contrast_at_minus_resolution": (contrast(-0.1), 20),
        "contrast_just_above_resolution": (contrast(0.1 + 1e-9), 20),
    }


def boundary_cases(scratch: Path) -> dict:
    """Production replay, the production tool and the grader against the reference on each edge recording."""
    rows = []
    for name, (rec, minimum) in _boundary_recordings().items():
        case = write_public_case(scratch, name, rec, "erp_mean_contrast", "Boundary case.")
        plan = AnalysisPlan(
            protocol_id="erp_mean_v0",
            roi_profile="centroparietal3",
            contrast=["target", "standard"],
            condition_map=rec.condition_map,
            minimum_count=minimum,
            apply_supplied_flags=True,
        )
        verifier = VerifierSpec(
            task_id=case.task_id,
            input_digest=case.input_digest,
            registry_version=case.registry_version,
            required_plan=plan,
        )
        reference = reference_result(case, rec.data, plan)
        evidence, values = replay_erp(scratch, case, plan, "p", "r")
        episode, qc, output = _episode_to_output(scratch, case, verifier)
        if output is None or output["abstention_reason"] is not None:
            reason = (qc if output is None else output)["abstention_reason"]
            receipt = qc["qc_id"] if output is None else output["receipt_id"]
            submission = _abstention(case.task_id, episode.plan_id, reason, receipt)
            tool_direction = None
        else:
            submission = _ok_submission(
                case.task_id,
                episode.plan_id,
                output["receipt_id"],
                plan.contrast,
                output["condition_values"],
                output["contrast_value"],
                output["direction"],
            )
            tool_direction = output["direction"]
        episode.submit_result(submission)
        checks = {
            "replay_outcome": evidence.abstention_reason == reference["reason"],
            "replay_trials": all(
                evidence.conditions[label].accepted_ids == condition["accepted"]
                and evidence.conditions[label].rejected == condition["rejected"]
                for label, condition in reference.get("conditions", {}).items()
            ),
            "replay_values": all(
                abs(values[label] - value) <= 1e-9 for label, value in (reference["condition_values"] or {}).items()
            ),
            "tool_direction": tool_direction == reference["direction"],
            "copied_submission_graded_correct": episode.grade(verifier).success,
        }
        rows.append({"case": name, "reference": reference["reason"] or reference["direction"], **checks})
    return {
        "cases": len(rows),
        "rows": rows,
        "failed": [
            row
            for row in rows
            if not all(
                row[key]
                for key in (
                    "replay_outcome",
                    "replay_trials",
                    "replay_values",
                    "tool_direction",
                    "copied_submission_graded_correct",
                )
            )
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument(
        "--scratch", required=True, type=Path, help="Empty directory for the shifted and boundary cases"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = {
        "submission_attacks": submission_attacks(args.public_root, args.dataset),
        "offset_invariance": offset_invariance(args.public_root, args.dataset, args.scratch / "shifted"),
        "boundary_cases": boundary_cases(args.scratch / "boundary"),
    }
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
