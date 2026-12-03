"""Deterministic analytic recordings with closed-form expected results, for reference and grader tests.

Independent of the production generator: these are hand-specified signals whose answers follow from
the protocol definitions, not from simulator parameters.
"""

from __future__ import annotations

import math

import numpy as np

from projects.eeg.reference.inputs import Recording

ALPHA_CHANNELS = ("Fz", "O1", "O2", "P3", "P4")
ERP_CHANNELS = ("Fz", "CPz", "Pz", "POz")
WINDOW = 500


def sinusoid(n_samples: int, freq_hz: float, peak_uv: float, phase: float = 0.0) -> np.ndarray:
    n = np.arange(n_samples, dtype=np.float64)
    return peak_uv * 1e-6 * np.sin(2.0 * math.pi * freq_hz * n / 250.0 + phase)


def build_alpha_recording(
    peaks_uv: dict[str, float],
    windows_per_condition: int = 20,
    freq_hz: float = 10.0,
    channels: tuple[str, ...] = ALPHA_CHANNELS,
    condition_map: dict[str, str] | None = None,
    noise_uv: float = 0.0,
    seed: int = 0,
) -> Recording:
    """Consecutive condition blocks; each block is an integer number of 500-sample windows.

    peaks_uv maps observed condition code -> sinusoid peak amplitude in µV (identical on all channels).
    """
    codes = list(peaks_uv)
    block = windows_per_condition * WINDOW
    data = np.zeros((len(channels), block * len(codes)), dtype=np.float64)
    spans = []
    for i, code in enumerate(codes):
        seg = sinusoid(block, freq_hz, peaks_uv[code])
        data[:, i * block : (i + 1) * block] = seg
        spans.append((i * block, (i + 1) * block, code))
    if noise_uv:
        data += np.random.default_rng(seed).normal(0.0, noise_uv * 1e-6, data.shape)
    cmap = condition_map if condition_map is not None else {"C1": "eyes_open", "C2": "eyes_closed"}
    return Recording(
        data=data,
        sfreq=250.0,
        ch_names=channels,
        unit="V",
        reference="Cz",
        ch_types=("eeg",) * len(channels),
        spans=tuple(spans),
        condition_map=cmap,
    )


def build_erp_recording(
    response_uv: dict[str, float],
    trials_per_condition: int = 30,
    spacing: int = 300,
    channels: tuple[str, ...] = ERP_CHANNELS,
    condition_map: dict[str, str] | None = None,
    offset_uv: float = 0.0,
) -> Recording:
    """Alternating events; each epoch has 0 baseline, a constant response over [s+75, s+125) and a
    +1 µV marker over [s+150, s+175) so every epoch clears the 0.5 µV flatness rule."""
    codes = list(response_uv)
    first = 100
    n_events = trials_per_condition * len(codes)
    n_samples = first + spacing * n_events + 300
    data = np.full((len(channels), n_samples), offset_uv * 1e-6, dtype=np.float64)
    events = []
    for k in range(n_events):
        code = codes[k % len(codes)]
        s = first + k * spacing
        data[:, s + 75 : s + 125] += response_uv[code] * 1e-6
        data[:, s + 150 : s + 175] += 1e-6
        events.append((f"ev{k:04d}", s, code))
    cmap = condition_map if condition_map is not None else {"S1": "condition_a", "S2": "condition_b"}
    return Recording(
        data=data,
        sfreq=250.0,
        ch_names=channels,
        unit="V",
        reference="average",
        ch_types=("eeg",) * len(channels),
        events=tuple(events),
        condition_map=cmap,
    )
