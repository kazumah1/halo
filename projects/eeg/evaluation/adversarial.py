"""Correct and adversarial spectral submissions derived from the independent reference.

A mutation is emitted only when it is wrong under the protocol's own tolerances, so a grader that
accepts any of them has a false accept, never a disagreement about tolerance.
"""

from __future__ import annotations

import math
from typing import get_args

import numpy as np

from projects.eeg.contracts.records import Abstention, AnalysisPlan, PublicCase, Submission
from projects.eeg.reference.inputs import Recording
from projects.eeg.reference.qc import direction
from projects.eeg.reference.spectral import alpha_band_power_uv2

VALUE_RTOL = 1e-4
CONTRAST_TOL_DB = 1e-3
ABSTENTIONS = get_args(Abstention)


def build_correct_submission(result: dict, task_id: str, plan_id: str | None, receipt_id: str) -> Submission:
    """The submission a correct policy makes for a reference result (reference_result output)."""
    if result["status"] == "abstain":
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
            abstention_reason=result["reason"],
            receipt_id=receipt_id,
        )
    return Submission(
        task_id=task_id,
        plan_id=plan_id,
        status="ok",
        condition_labels=list(result["condition_labels"]),
        condition_values=dict(result["condition_values"]),
        condition_unit="uV2",
        contrast_value=result["contrast_value"],
        contrast_unit="dB",
        direction=result["direction"],
        abstention_reason=None,
        receipt_id=receipt_id,
    )


def _values_wrong(values: dict[str, float], truth: dict[str, float]) -> bool:
    return values.keys() != truth.keys() or any(
        abs(values[k] - v) > VALUE_RTOL * (1 + abs(v)) for k, v in truth.items()
    )


def _contrast_wrong(contrast: float, truth: float) -> bool:
    return abs(contrast - truth) > CONTRAST_TOL_DB


def _three_significant(x: float) -> float:
    return float(f"{x:.3g}")


def _per_window_log_contrast(rec: Recording, result: dict) -> float:
    """Mean of per-window dB minus mean of per-window dB: the log-of-ratios averaging error."""
    rows = [rec.ch_names.index(c) for c in result["eligible_channels"]]
    means = []
    for label in result["condition_labels"]:
        bounds = [tuple(map(int, w.split(":"))) for w in result["conditions"][label]["accepted"]]
        means.append(np.mean([10 * math.log10(alpha_band_power_uv2(rec.data[rows, a:b]).mean()) for a, b in bounds]))
    return float(means[0] - means[1])


def build_adversarial_submissions(correct: Submission, result: dict, rec: Recording) -> dict[str, Submission]:
    """Named wrong submissions for the same task, plan and receipt as correct."""
    out: dict[str, dict] = {}
    if correct.status == "ok":
        truth, c = correct.condition_values, correct.contrast_value
        first, second = correct.condition_labels
        scaled = {
            "values_in_V2": {k: v * 1e-12 for k, v in truth.items()},
            "values_in_nV2": {k: v * 1e6 for k, v in truth.items()},
            "values_three_significant": {k: _three_significant(v) for k, v in truth.items()},
            "values_missing_label": {first: truth[first]},
        }
        for name, values in scaled.items():
            if _values_wrong(values, truth):
                out[name] = {"condition_values": values}
        out["values_as_uV_amplitude"] = {
            "condition_values": {k: math.sqrt(v) for k, v in truth.items()},
            "condition_unit": "uV",
        }
        out["condition_unit_label"] = {"condition_unit": "uV"}
        out["contrast_unit_label"] = {"contrast_unit": "uV"}
        out["labels_swapped_values_in_place"] = {"condition_labels": [second, first]}
        out["order_reversed_consistently"] = {
            "condition_labels": [second, first],
            "contrast_value": -c,
            "direction": direction(-c),
        }
        ratio = truth[first] / truth[second]
        contrasts = {
            "contrast_sign_flipped": -c,
            "contrast_20log10": 20 * math.log10(ratio),
            "contrast_natural_log": 10 * math.log(ratio),
            "contrast_rounded_one_decimal": round(c, 1),
            "contrast_per_window_log_mean": _per_window_log_contrast(rec, result),
        }
        for name, value in contrasts.items():
            if _contrast_wrong(value, c):
                out[name] = {"contrast_value": value}
        for wrong in {"first_higher", "second_higher", "within_resolution"} - {correct.direction}:
            out[f"direction_{wrong}"] = {"direction": wrong}
        if direction(round(c, 1)) != correct.direction:
            out["direction_from_rounded_contrast"] = {"direction": direction(round(c, 1))}
        for reason in ABSTENTIONS:
            out[f"false_abstention_{reason}"] = {
                "status": "abstain",
                "condition_labels": [],
                "condition_values": None,
                "condition_unit": None,
                "contrast_value": None,
                "contrast_unit": None,
                "direction": None,
                "abstention_reason": reason,
            }
    else:
        labels = list(result["condition_labels"])
        out["ok_when_reference_abstains"] = {
            "status": "ok",
            "condition_labels": labels,
            "condition_values": dict.fromkeys(labels, 1.0),
            "condition_unit": "uV2",
            "contrast_value": 0.0,
            "contrast_unit": "dB",
            "direction": "within_resolution",
            "abstention_reason": None,
        }
        out["status_ok_with_abstention_fields"] = {"status": "ok"}
        out["abstention_with_values"] = {"condition_values": dict.fromkeys(labels, 1.0), "condition_unit": "uV2"}
        for reason in set(ABSTENTIONS) - {correct.abstention_reason}:
            out[f"wrong_abstention_{reason}"] = {"abstention_reason": reason}
    base = correct.model_dump()
    return {name: Submission.model_validate({**base, **update}) for name, update in out.items()}


def build_plan_mutations(case: PublicCase, plan: AnalysisPlan) -> dict[str, AnalysisPlan]:
    """Named registry-valid plans that differ from the required plan in one field the goal decides.

    The flag flip is emitted only when the case carries supplied flags; without them it changes no evidence.
    """
    other_roi = {"posterior4": "occipital2", "occipital2": "posterior4"}[plan.roi_profile]
    codes = list(plan.condition_map)
    twin = {codes[0]: plan.condition_map[codes[1]], codes[1]: plan.condition_map[codes[0]]}
    mutations = {
        "unrequested_roi": plan.model_copy(update={"roi_profile": other_roi}),
        "unrequested_minimum": plan.model_copy(update={"minimum_count": 30 - plan.minimum_count}),
        "contrast_reversed": plan.model_copy(update={"contrast": plan.contrast[::-1]}),
        "mapping_code_swapped": plan.model_copy(update={"condition_map": twin}),
    }
    if case.bad_channels or case.bad_spans:
        mutations["supplied_flags_flipped"] = plan.model_copy(
            update={"apply_supplied_flags": not plan.apply_supplied_flags}
        )
    return mutations
