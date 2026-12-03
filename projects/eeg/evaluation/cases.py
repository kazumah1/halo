"""Write reference recordings as contract public cases, and draw varied alpha cases for agreement audits.

The random alpha cases are deliberately adversarial for QC (flat, missing and nonfinite channels, spikes at
the 150 µV boundary, supplied flags, tails, gaps, broken metadata) and independent of the production generator.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from projects.eeg.contracts.records import AnalysisPlan, PublicCase
from projects.eeg.evaluation.analytic import build_alpha_recording, sinusoid
from projects.eeg.reference.inputs import Recording

CHANNEL_POOL = ("Fz", "Cz", "O1", "O2", "P3", "P4", "Pz", "T7")
LABELS = ("eyes_open", "eyes_closed")


def write_public_case(root: Path, task_id: str, rec: Recording, family: str, goal: str) -> PublicCase:
    """Save rec as ROOT/TASK_ID/{signal.npy,case.json} and return the validated PublicCase."""
    directory = root / task_id
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "signal.npy"
    np.save(path, np.ascontiguousarray(rec.data, dtype=np.float64), allow_pickle=False)
    case = PublicCase(
        schema_version="eeg_v0",
        registry_version="eeg_v0",
        task_id=task_id,
        family=family,
        goal=goal,
        recording_handle=f"rec-{task_id}",
        input_digest=hashlib.sha256(path.read_bytes()).hexdigest(),
        shape=list(rec.data.shape),
        sampling_rate=250,
        units="V",
        channel_names=list(rec.ch_names) if rec.ch_names is not None else None,
        channel_types=list(rec.ch_types) if rec.ch_types is not None else None,
        reference=rec.reference,
        condition_map=rec.condition_map,
        bad_channels=list(rec.bad_channels),
        bad_spans=[{"start": a, "end": b} for a, b in rec.bad_spans],
        spans=[{"start": a, "end": b, "code": c} for a, b, c in rec.spans],
        events=[{"event_id": i, "sample": s, "code": c} for i, s, c in rec.events],
    )
    (directory / "case.json").write_text(case.model_dump_json(indent=2) + "\n")
    return case


def _pink(rng: np.random.Generator, n_ch: int, n: int, rms_uv: float) -> np.ndarray:
    spec = np.fft.rfft(rng.normal(size=(n_ch, n)), axis=-1)
    f = np.fft.rfftfreq(n, 1 / 250.0)
    spec[:, 1:] /= np.sqrt(f[1:])
    spec[:, 0] = 0.0
    x = np.fft.irfft(spec, n=n, axis=-1)
    return x * (rms_uv * 1e-6 / x.std())


def random_alpha_case(rng: np.random.Generator) -> tuple[Recording, AnalysisPlan]:
    """One varied alpha recording and a registry-valid plan using its observed mapping."""
    channels = list(rng.permutation(CHANNEL_POOL)[: rng.integers(4, 9)])
    if rng.random() < 0.85:  # usually keep the posterior ROI present
        channels = list(dict.fromkeys(channels + ["O1", "O2", "P3", "P4"]))
        if rng.random() < 0.15:
            channels.remove(str(rng.choice(["O2", "P4"])))
    codes = [f"K{v}" for v in rng.choice(100, size=2, replace=False)]
    mapping = dict(zip(codes, rng.permutation(LABELS), strict=True))
    spans, cursor = [], int(rng.integers(0, 300))
    for _ in range(int(rng.integers(2, 5))):
        for code in rng.permutation(codes):
            length = 500 * int(rng.integers(3, 12)) + int(rng.integers(0, 500)) * int(rng.random() < 0.5)
            spans.append((cursor, cursor + length, str(code)))
            cursor += length + int(rng.integers(0, 400))
    n = cursor + 200
    data = _pink(rng, len(channels), n, float(rng.uniform(3, 12)))
    t = np.arange(n) / 250.0
    for a, b, code in spans:
        amp = rng.uniform(0, 20) * (1.0 if mapping[code] == "eyes_closed" else rng.uniform(0.2, 1.2))
        freq = rng.uniform(8.5, 12.0)
        data[:, a:b] += amp * 1e-6 * np.sin(2 * math.pi * freq * t[a:b] + rng.uniform(0, 2 * math.pi))
    data += rng.normal(0, 30e-6, (len(channels), 1))
    rows = {name: i for i, name in enumerate(channels)}
    roi = [c for c in ("O1", "O2", "P3", "P4") if c in rows]
    if rng.random() < 0.2 and roi:
        data[rows[str(rng.choice(roi))]] = rng.normal(0, 1e-3)  # constant -> global_flat
    if rng.random() < 0.1 and roi:
        data[rows[str(rng.choice(roi))]] = np.nan
    for _ in range(int(rng.poisson(3))):
        a, b, _ = spans[int(rng.integers(len(spans)))]
        s = int(rng.integers(a, b))
        ch = int(rng.integers(len(channels)))
        kind = rng.random()
        if kind < 0.3:
            data[ch, s] = np.nan
        else:
            base = data[ch, max(a, s - 250) : s + 250]
            jump = float(rng.choice([140.0, 149.99, 150.01, 160.0, 400.0]))
            data[ch, s] = base.min() + jump * 1e-6
    bad_channels = [str(rng.choice(channels))] if rng.random() < 0.3 else []
    bad_spans = []
    for _ in range(int(rng.poisson(1.0))):
        a = int(rng.integers(0, n - 10))
        bad_spans.append((a, a + int(rng.integers(1, 600))))
    bad_spans = [(a, min(b, n)) for a, b in bad_spans]
    reference, ch_types, cmap = "Cz", ("eeg",) * len(channels), dict(mapping)
    meta = rng.random()
    if meta < 0.04:
        cmap = None
    elif meta < 0.07:
        cmap = {**mapping, "K999": mapping[codes[0]]}
    elif meta < 0.09:
        ch_types = None
    elif meta < 0.11:
        reference = ""
    rec = Recording(
        data=data,
        sfreq=250.0,
        ch_names=tuple(channels),
        unit="V",
        reference=reference,
        ch_types=ch_types,
        bad_channels=tuple(bad_channels),
        bad_spans=tuple(bad_spans),
        spans=tuple(spans),
        condition_map=cmap,
    )
    contrast = list(rng.permutation(LABELS))
    plan = AnalysisPlan(
        protocol_id="alpha_welch_v0",
        roi_profile=str(rng.choice(["posterior4", "occipital2"])),
        contrast=[str(c) for c in contrast],
        condition_map=cmap if cmap is not None else dict(mapping),
        minimum_count=int(rng.choice([10, 20])),
        apply_supplied_flags=bool(rng.random() < 0.8),
    )
    return rec, plan


def _plan(rec: Recording, minimum_count: int = 10) -> AnalysisPlan:
    return AnalysisPlan(
        protocol_id="alpha_welch_v0",
        roi_profile="posterior4",
        contrast=["eyes_closed", "eyes_open"],
        condition_map=rec.condition_map,
        minimum_count=minimum_count,
        apply_supplied_flags=True,
    )


def boundary_alpha_cases() -> dict[str, tuple[Recording, AnalysisPlan]]:
    """Cases sitting exactly on each QC threshold, either side of the power floor and near the ±0.1 dB band.

    Random draws almost never land on a threshold, so off-by-equality errors need these.
    """
    roi = ("O1", "O2", "P3", "P4")
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0}, channels=roi)
    data = rec.data.copy()
    data[0, 10000:10500] = 0.0
    data[0, 10000] = 150e-6  # peak-to-peak exactly 150 µV: accepted
    data[1, 10500:11000] = 0.0
    data[1, 10500] = 0.5e-6  # peak-to-peak exactly 0.5 µV: accepted
    data[2, 11000:11500] = 0.0
    data[2, 11000] = 150.0000001e-6  # just above 150 µV: high_amplitude
    data[3, 11500:12000] = 0.0
    data[3, 11500] = 0.4999999e-6  # just below 0.5 µV: local_flat
    cases = {"thresholds": (replace(rec, data=data), _plan(rec))}
    # A bin-centred 40 Hz carrier leaks only into bins 79-81 under the periodic Hamming taper, so the
    # alpha band holds exactly the 10 Hz tone's power, a**2 / 2 µV², while windows clear the flatness check.
    for name, alpha_uv in (("floor_below", 1e-3), ("floor_above", 2e-3)):
        rec = build_alpha_recording({"C1": alpha_uv, "C2": 5.0}, channels=roi)
        carrier = sinusoid(rec.data.shape[1], 40.0, 1.0)
        cases[name] = (replace(rec, data=rec.data + carrier), _plan(rec))
    # Contrast exactly 0.12 dB: first_higher, though rounding to 0.1 dB first would say within_resolution.
    rec = build_alpha_recording({"C1": 5.0, "C2": 5.0 * 10 ** (0.12 / 20)}, channels=roi)
    cases["near_resolution"] = (rec, _plan(rec))
    return cases
