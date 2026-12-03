"""Map contract records onto the reference inputs, and reference results back onto contract Evidence.

Only schemas and metadata parsing are shared with production; every calculation stays in this package.
"""

from __future__ import annotations

import numpy as np

from projects.eeg.contracts.records import AnalysisPlan, ConditionEvidence, Evidence, PublicCase

from .erp import reference_erp
from .inputs import Plan, Recording
from .spectral import reference_alpha


def build_recording(case: PublicCase, signal: np.ndarray) -> Recording:
    return Recording(
        data=np.asarray(signal, dtype=np.float64),
        sfreq=float(case.sampling_rate),
        ch_names=tuple(case.channel_names) if case.channel_names is not None else None,
        unit=case.units,
        reference=case.reference,
        ch_types=tuple(case.channel_types) if case.channel_types is not None else None,
        bad_channels=tuple(case.bad_channels),
        bad_spans=tuple((s.start, s.end) for s in case.bad_spans),
        spans=tuple((s.start, s.end, s.code) for s in case.spans),
        events=tuple((e.event_id, e.sample, e.code) for e in case.events),
        condition_map=dict(case.condition_map) if case.condition_map is not None else None,
    )


def build_plan(plan: AnalysisPlan) -> Plan:
    return Plan(
        protocol_id=plan.protocol_id,
        roi_profile=plan.roi_profile,
        contrast=(plan.contrast[0], plan.contrast[1]),
        minimum_count=plan.minimum_count,
        apply_supplied_flags=plan.apply_supplied_flags,
        condition_map=dict(plan.condition_map),
    )


def reference_result(case: PublicCase, signal: np.ndarray, plan: AnalysisPlan) -> dict:
    run = reference_alpha if plan.protocol_id == "alpha_welch_v0" else reference_erp
    return run(build_recording(case, signal), build_plan(plan))


def reference_evidence(
    case: PublicCase, signal: np.ndarray, plan: AnalysisPlan, plan_id: str | None, receipt_id: str
) -> tuple[Evidence, dict[str, float]]:
    """Contract-shaped evidence and condition values (empty on abstention) computed by the reference."""
    res = reference_result(case, signal, plan)
    eligible = res.get("eligible_channels", [])
    excluded = res.get("excluded_channels", {})
    if res.get("reason") == "insufficient_roi_channels":
        eligible = res["abstain_detail"]["eligible"]
        excluded = res["abstain_detail"]["excluded"]
    conditions = {
        label: ConditionEvidence(
            candidate_ids=cond["candidates"],
            accepted_ids=cond["accepted"],
            rejected=cond["rejected"],
            discarded_tail_samples=cond.get("discarded_tail_samples", 0),
        )
        for label, cond in res.get("conditions", {}).items()
    }
    evidence = Evidence(
        task_id=case.task_id,
        input_digest=case.input_digest,
        plan_id=plan_id,
        receipt_id=receipt_id,
        eligible_channels=list(eligible),
        excluded_channels=dict(excluded),
        conditions=conditions,
        abstention_reason=res["reason"],
    )
    return evidence, (res["condition_values"] or {}) if res["status"] == "ok" else {}
