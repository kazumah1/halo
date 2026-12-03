"""Metadata resolution, channel eligibility and segment rejection for the independent reference.

All amplitude thresholds are compared in µV after converting each sample (x * 1e6) first, then
taking max - min over finite samples. Equality at a threshold passes. See agent-docs/eeg/protocol-review.md, Q1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .inputs import ROI_PROFILES, DatasetValidationError, Plan, Recording

FLAT_UV = 0.5
PTP_MAX_UV = 150.0
MIN_RETENTION = 0.5


class Abstain(Exception):
    def __init__(self, reason: str, detail: dict | None = None):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail or {}


@dataclass(frozen=True)
class ChannelSelection:
    eligible: tuple[str, ...]
    eligible_rows: tuple[int, ...]
    excluded: dict[str, str]


def resolve_condition_codes(rec: Recording, plan: Plan) -> dict[str, str]:
    """Semantic label -> the single observed code mapping to it, else Abstain(insufficient_metadata)."""
    if rec.ch_names is None or rec.ch_types is None or rec.unit is None or not rec.reference:
        raise Abstain("insufficient_metadata", {"missing": "channel names/types, unit or reference"})
    if not rec.condition_map:
        raise Abstain("insufficient_metadata", {"missing": "condition_map"})
    if plan.condition_map is not None and plan.condition_map != rec.condition_map:
        raise DatasetValidationError("committed condition_map differs from the recording metadata")
    unmapped = sorted({code for _, _, code in rec.spans if code not in rec.condition_map})
    if unmapped:
        raise Abstain("insufficient_metadata", {"unmapped_span_codes": unmapped})
    resolved = {}
    for label in plan.contrast:
        codes = sorted(code for code, lab in rec.condition_map.items() if lab == label)
        if len(codes) != 1:
            raise Abstain("insufficient_metadata", {"label": label, "codes": codes})
        resolved[label] = codes[0]
    return resolved


def _ptp_uv(x_volts: np.ndarray) -> float:
    x = x_volts * 1e6
    return float(np.max(x) - np.min(x))


def select_channels(rec: Recording, plan: Plan) -> ChannelSelection:
    roi, minimum = ROI_PROFILES[plan.roi_profile]
    names = list(rec.ch_names or ())
    eligible, rows, excluded = [], [], {}
    for name in roi:
        if name not in names:
            excluded[name] = "missing"
            continue
        if plan.apply_supplied_flags and name in rec.bad_channels:
            excluded[name] = "supplied_bad"
            continue
        row = names.index(name)
        x = rec.data[row]
        finite = x[np.isfinite(x)]
        if finite.size < 2:
            excluded[name] = "insufficient_observations"
        elif _ptp_uv(finite) < FLAT_UV:
            excluded[name] = "global_flat"
        else:
            eligible.append(name)
            rows.append(row)
    if len(eligible) < minimum:
        raise Abstain("insufficient_roi_channels", {"eligible": eligible, "excluded": excluded, "minimum": minimum})
    return ChannelSelection(tuple(eligible), tuple(rows), excluded)


def overlaps(a: int, b: int, c: int, d: int) -> bool:
    """Half-open [a, b) and [c, d) share at least one sample; touching endpoints do not overlap."""
    return a < d and c < b


def segment_rejection(rec: Recording, plan: Plan, rows: tuple[int, ...], start: int, stop: int) -> str | None:
    """Reason a candidate [start, stop) is rejected, or None.

    Precedence and codes follow the contract: nonfinite, high_amplitude, local_flat, supplied_bad_span.
    """
    seg = rec.data[list(rows), start:stop]
    if not np.all(np.isfinite(seg)):
        return "nonfinite"
    seg_uv = seg * 1e6
    ptp = seg_uv.max(axis=1) - seg_uv.min(axis=1)
    if np.any(ptp > PTP_MAX_UV):
        return "high_amplitude"
    if np.any(ptp < FLAT_UV):
        return "local_flat"
    if plan.apply_supplied_flags and any(overlaps(start, stop, c, d) for c, d in rec.bad_spans):
        return "supplied_bad_span"
    return None


def check_retention(candidates: int, accepted: int, minimum: int) -> bool:
    return candidates > 0 and accepted >= minimum and accepted >= MIN_RETENTION * candidates


def direction(value: float) -> str:
    if value > 0.1:
        return "first_higher"
    if value < -0.1:
        return "second_higher"
    return "within_resolution"
