"""Independent reference for protocol alpha_welch_v0.

Uses an explicit DFT basis restricted to the alpha bins (k = 16..25) instead of an FFT or
scipy.signal.welch, so it shares no spectral code path with the production tool or grader.
"""

from __future__ import annotations

import math

import numpy as np

from .inputs import Plan, Recording, validate_plan, validate_recording
from .qc import Abstain, check_retention, direction, resolve_condition_codes, segment_rejection, select_channels

WINDOW_LEN = 500
ALPHA_BINS = tuple(range(16, 26))  # 8.0 <= f < 13.0 Hz at 0.5 Hz spacing
BIN_WIDTH_HZ = 0.5
POWER_FLOOR_UV2 = 1e-6


def _alpha_basis() -> tuple[np.ndarray, np.ndarray, float]:
    n = np.arange(WINDOW_LEN, dtype=np.float64)
    taper = np.array([0.54 - 0.46 * math.cos(2.0 * math.pi * i / WINDOW_LEN) for i in range(WINDOW_LEN)])
    k = np.array(ALPHA_BINS, dtype=np.float64)[:, None]
    phase = 2.0 * math.pi * k * n[None, :] / WINDOW_LEN
    return taper * np.cos(phase), taper * np.sin(phase), float(np.dot(taper, taper))


_COS, _SIN, _TAPER_ENERGY = _alpha_basis()


def alpha_band_power_uv2(segment_volts: np.ndarray) -> np.ndarray:
    """Integrated 8–13 Hz one-sided PSD (µV²) of each row of a [channel, 500] segment."""
    centered = segment_volts - segment_volts.mean(axis=1, keepdims=True)
    re = centered @ _COS.T
    im = centered @ _SIN.T
    # one-sided density: 2|X|^2 / (fs * sum w^2); none of bins 16..25 is DC or Nyquist
    density = 2.0 * (re**2 + im**2) / (250.0 * _TAPER_ENERGY)
    return density.sum(axis=1) * BIN_WIDTH_HZ * 1e12


def _windows(rec: Recording, code: str) -> tuple[list[tuple[int, int]], int]:
    windows, tail_samples = [], 0
    for start, end, span_code in rec.spans:
        if span_code != code:
            continue
        a = start
        while a + WINDOW_LEN <= end:
            windows.append((a, a + WINDOW_LEN))
            a += WINDOW_LEN
        tail_samples += end - a
    return windows, tail_samples


def reference_alpha(rec: Recording, plan: Plan) -> dict:
    validate_recording(rec)
    validate_plan(plan)
    if plan.protocol_id != "alpha_welch_v0":
        raise ValueError("reference_alpha requires alpha_welch_v0")
    out: dict = {
        "protocol_id": plan.protocol_id,
        "roi_profile": plan.roi_profile,
        "condition_labels": list(plan.contrast),
    }
    try:
        codes = resolve_condition_codes(rec, plan)
        sel = select_channels(rec, plan)
        out.update(eligible_channels=list(sel.eligible), excluded_channels=dict(sel.excluded))
        per_cond, failed = {}, []
        for label in plan.contrast:
            wins, tail_samples = _windows(rec, codes[label])
            accepted, rejected = [], {}
            for a, b in wins:
                reason = segment_rejection(rec, plan, sel.eligible_rows, a, b)
                if reason is None:
                    accepted.append((a, b))
                else:
                    rejected[f"{a}:{b}"] = reason
            per_cond[label] = {
                "code": codes[label],
                "candidates": [f"{a}:{b}" for a, b in wins],
                "accepted": [f"{a}:{b}" for a, b in accepted],
                "rejected": rejected,
                "discarded_tail_samples": tail_samples,
                "n_candidates": len(wins),
                "n_accepted": len(accepted),
                "retention": (len(accepted) / len(wins)) if wins else 0.0,
                "_accepted_bounds": accepted,
            }
            if not check_retention(len(wins), len(accepted), plan.minimum_count):
                failed.append(label)
        out["conditions"] = per_cond
        if failed:
            raise Abstain("insufficient_clean_windows", {"failed_conditions": failed})
        powers = {}
        for label in plan.contrast:
            vals = [
                alpha_band_power_uv2(rec.data[list(sel.eligible_rows), a:b])
                for a, b in per_cond[label]["_accepted_bounds"]
            ]
            powers[label] = float(np.mean(np.concatenate(vals)))
        low = [lab for lab in plan.contrast if powers[lab] < POWER_FLOOR_UV2]
        if low:
            raise Abstain("unresolvable_band_power", {"failed_conditions": low})
        first, second = plan.contrast
        contrast = 10.0 * math.log10(powers[first] / powers[second])
        out.update(
            status="ok",
            reason=None,
            condition_values=powers,
            condition_unit="uV2",
            contrast_value=contrast,
            contrast_unit="dB",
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
    for cond in out.get("conditions", {}).values():
        cond.pop("_accepted_bounds", None)
    return out
