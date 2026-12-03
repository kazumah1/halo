"""Minimal input records for the independent EEG reference.

Deliberately independent of the production contract (projects/eeg/contracts): an adapter maps
PublicCase/AnalysisPlan onto these once the contract commit exists. Units: volts in, µV/µV²/dB out.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SFREQ_HZ = 250.0

# ROI profile -> (channels, minimum eligible). Exact, case-sensitive name match (agent-docs/eeg/protocol-review.md, Q3).
ROI_PROFILES: dict[str, tuple[tuple[str, ...], int]] = {
    "posterior4": (("O1", "O2", "P3", "P4"), 3),
    "occipital2": (("O1", "O2"), 2),
    "centroparietal3": (("CPz", "Pz", "POz"), 2),
    "parietal1": (("Pz",), 1),
}
FAMILY_PROFILES = {
    "alpha_welch_v0": ("posterior4", "occipital2"),
    "erp_mean_v0": ("centroparietal3", "parietal1"),
}
FAMILY_MINIMA = {"alpha_welch_v0": (10, 20), "erp_mean_v0": (20, 30)}


class DatasetValidationError(ValueError):
    """Input the v0 contract rejects before an episode (not an abstention)."""


@dataclass(frozen=True)
class Recording:
    data: np.ndarray  # float64 [channel, sample], volts as stored
    sfreq: float
    ch_names: tuple[str, ...] | None  # None -> insufficient_metadata
    unit: str | None  # must be "V"; None -> insufficient_metadata
    reference: str | None  # None or empty -> insufficient_metadata
    ch_types: tuple[str, ...] | None  # None -> insufficient_metadata
    bad_channels: tuple[str, ...] = ()
    bad_spans: tuple[tuple[int, int], ...] = ()  # half-open sample spans
    # alpha: (start, end, code) half-open condition spans; erp: (event_id, sample, code) events
    spans: tuple[tuple[int, int, str], ...] = ()
    events: tuple[tuple[str, int, str], ...] = ()
    condition_map: dict[str, str] | None = None  # observed code -> semantic label


@dataclass(frozen=True)
class Plan:
    protocol_id: str
    roi_profile: str
    contrast: tuple[str, str]  # ordered semantic labels [A, B]
    minimum_count: int
    apply_supplied_flags: bool = True
    condition_map: dict[str, str] | None = None  # committed mapping; must equal the recording's
    extra: dict = field(default_factory=dict)


def validate_recording(rec: Recording) -> None:
    """Raise DatasetValidationError for inputs outside the v0 contract (rate, dtype, shape, unit)."""
    if rec.sfreq != SFREQ_HZ:
        raise DatasetValidationError(f"sampling rate {rec.sfreq} Hz != 250 Hz; resampling is forbidden")
    if not isinstance(rec.data, np.ndarray) or rec.data.dtype != np.float64 or rec.data.ndim != 2:
        raise DatasetValidationError("signal must be float64 ndarray [channel, sample]")
    if rec.unit is not None and rec.unit != "V":
        raise DatasetValidationError(f"declared unit {rec.unit!r} is not 'V'")
    if rec.ch_names is not None and len(rec.ch_names) != rec.data.shape[0]:
        raise DatasetValidationError("channel-name count does not match signal rows")
    if rec.ch_names is not None and len(set(rec.ch_names)) != len(rec.ch_names):
        raise DatasetValidationError("duplicate channel names")


def validate_plan(plan: Plan) -> None:
    if plan.protocol_id not in FAMILY_PROFILES:
        raise DatasetValidationError(f"unknown protocol {plan.protocol_id!r}")
    if plan.roi_profile not in FAMILY_PROFILES[plan.protocol_id]:
        raise DatasetValidationError(f"ROI {plan.roi_profile!r} not registered for {plan.protocol_id}")
    if plan.minimum_count not in FAMILY_MINIMA[plan.protocol_id]:
        raise DatasetValidationError(f"minimum {plan.minimum_count} not registered for {plan.protocol_id}")
    if len(plan.contrast) != 2 or plan.contrast[0] == plan.contrast[1]:
        raise DatasetValidationError("contrast must be two distinct ordered labels")
