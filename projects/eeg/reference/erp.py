"""Independent reference for protocol erp_mean_v0 using exact integer sample indices.

Epoch [s-50, s+200); baseline [s-50, s); measurement [s+75, s+125). QC on the whole epoch before
baseline correction. Equal weights over measurement samples, eligible channels and accepted trials.
"""

from __future__ import annotations

import numpy as np

from .inputs import Plan, Recording, validate_plan, validate_recording
from .qc import Abstain, check_retention, direction, resolve_condition_codes, segment_rejection, select_channels

PRE = 50
POST = 200
MEAS = (75, 125)


def reference_erp(rec: Recording, plan: Plan) -> dict:
    validate_recording(rec)
    validate_plan(plan)
    if plan.protocol_id != "erp_mean_v0":
        raise ValueError("reference_erp requires erp_mean_v0")
    n_samples = rec.data.shape[1]
    out: dict = {
        "protocol_id": plan.protocol_id,
        "roi_profile": plan.roi_profile,
        "condition_labels": list(plan.contrast),
    }
    try:
        codes = resolve_condition_codes(rec, plan)
        sel = select_channels(rec, plan)
        out.update(eligible_channels=list(sel.eligible), excluded_channels=dict(sel.excluded))
        rows = list(sel.eligible_rows)
        per_cond, failed, accepted_by = {}, [], {}
        for label in plan.contrast:
            cands, accepted, rejected = [], [], {}
            for eid, s, code in rec.events:
                if code != codes[label]:
                    continue
                cands.append(eid)
                if s - PRE < 0 or s + POST > n_samples:
                    rejected[eid] = "incomplete"
                    continue
                reason = segment_rejection(rec, plan, sel.eligible_rows, s - PRE, s + POST)
                if reason is None:
                    accepted.append((eid, s))
                else:
                    rejected[eid] = reason
            per_cond[label] = {
                "code": codes[label],
                "candidates": cands,
                "accepted": [e for e, _ in accepted],
                "rejected": rejected,
                "n_candidates": len(cands),
                "n_accepted": len(accepted),
                "retention": (len(accepted) / len(cands)) if cands else 0.0,
            }
            accepted_by[label] = [s for _, s in accepted]
            if not check_retention(len(cands), len(accepted), plan.minimum_count):
                failed.append(label)
        out["conditions"] = per_cond
        if failed:
            raise Abstain("insufficient_clean_trials", {"failed_conditions": failed})
        means = {}
        for label in plan.contrast:
            trial_vals = []
            for s in accepted_by[label]:
                base = rec.data[rows, s - PRE : s].mean(axis=1)
                resp = rec.data[rows, s + MEAS[0] : s + MEAS[1]].mean(axis=1)
                trial_vals.append(resp - base)
            means[label] = float(np.mean(np.stack(trial_vals)) * 1e6)
        first, second = plan.contrast
        contrast = means[first] - means[second]
        out.update(
            status="ok",
            reason=None,
            condition_values=means,
            condition_unit="uV",
            contrast_value=contrast,
            contrast_unit="uV",
            direction=direction(contrast),
        )
    except Abstain as abst:
        out.update(
            status="abstain",
            reason=abst.reason,
            abstain_detail=abst.detail,
            condition_values=None,
            condition_unit=None,
            contrast_value=None,
            contrast_unit=None,
            direction=None,
        )
    return out
