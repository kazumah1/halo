"""Plausible but non-conforming alpha/ERP pipelines, and how far each lands from the protocol value.

Used to check that the grader's numeric tolerances separate a wrong analysis from the right one:
a variant that stays inside tolerance on realistic signals is undetectable by numbers alone.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.signal

from projects.eeg.reference.spectral import alpha_band_power_uv2

FS = 250.0
POWER_RTOL = 1e-4
DB_ATOL = 1e-3
UV_ATOL = 1e-3
ERP_PRE, ERP_MEAS = 50, (75, 125)


def _welch_band(
    seg: np.ndarray,
    *,
    window="hamming",
    nperseg=500,
    noverlap=0,
    nfft=None,
    detrend="constant",
    fmax_inclusive=False,
    integrate="rect",
    scaling="density",
) -> np.ndarray:
    f, pxx = scipy.signal.welch(
        seg,
        fs=FS,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend=detrend,
        scaling=scaling,
        axis=-1,
    )
    band = (f >= 8.0) & ((f <= 13.0) if fmax_inclusive else (f < 13.0))
    if integrate == "trapz":
        return np.trapezoid(pxx[:, band], f[band], axis=-1) * 1e12
    if integrate == "sum":
        return pxx[:, band].sum(axis=-1) * 1e12
    return pxx[:, band].sum(axis=-1) * (f[1] - f[0]) * 1e12


def _sym_hamming(seg: np.ndarray) -> np.ndarray:
    w = np.hamming(seg.shape[-1])
    x = seg - seg.mean(axis=-1, keepdims=True)
    p = np.abs(np.fft.rfft(w * x, axis=-1)) ** 2 / (FS * np.sum(w**2))
    p[:, 1:-1] *= 2.0
    return p[:, 16:26].sum(axis=-1) * 0.5 * 1e12


ALPHA_VARIANTS = {
    "symmetric_hamming": _sym_hamming,
    "hann_window": lambda s: _welch_band(s, window="hann"),
    "boxcar_window": lambda s: _welch_band(s, window="boxcar"),
    "include_13hz": lambda s: _welch_band(s, fmax_inclusive=True),
    "trapezoid_integration": lambda s: _welch_band(s, integrate="trapz"),
    "sum_without_bin_width": lambda s: _welch_band(s, integrate="sum"),
    "linear_detrend": lambda s: _welch_band(s, detrend="linear"),
    "zero_pad_1000": lambda s: _welch_band(s, nfft=1000),
    "welch_250_50pct_overlap": lambda s: _welch_band(s, nperseg=250, noverlap=125),
    "spectrum_scaling": lambda s: _welch_band(s, scaling="spectrum"),
}


def alpha_discriminability(n_cases: int = 200, seed: int = 0) -> dict[str, dict[str, float]]:
    """Fraction of random 1/f-plus-alpha windows on which each variant falls outside the power tolerance."""
    rng = np.random.default_rng(seed)
    results = {name: [] for name in ALPHA_VARIANTS}
    for _ in range(n_cases):
        seg = _pink_alpha_segment(rng)
        ref = alpha_band_power_uv2(seg)
        for name, fn in ALPHA_VARIANTS.items():
            got = fn(seg)
            tol = 1e-4 + POWER_RTOL * np.abs(ref)
            results[name].append(float(np.mean(np.abs(got - ref) > tol)))
    return {name: {"detected_fraction": float(np.mean(v))} for name, v in results.items()}


def _pink_alpha_segment(rng: np.random.Generator, n_ch: int = 4) -> np.ndarray:
    white = rng.normal(size=(n_ch, 500))
    spec = np.fft.rfft(white, axis=-1)
    f = np.fft.rfftfreq(500, 1 / FS)
    spec[:, 1:] /= np.sqrt(f[1:])
    spec[:, 0] = 0.0
    pink = np.fft.irfft(spec, n=500, axis=-1)
    pink *= rng.uniform(5e-6, 15e-6) / pink.std()
    t = np.arange(500) / FS
    alpha = rng.uniform(0, 20e-6) * np.sin(2 * math.pi * rng.uniform(8.5, 12.0) * t + rng.uniform(0, 2 * math.pi))
    return pink + alpha + rng.normal(0, 20e-6)


def _erp_mean(data: np.ndarray, events: list[int], base: tuple[int, int], meas: tuple[int, int]) -> float:
    vals = [
        data[:, s + meas[0] : s + meas[1]].mean(axis=1) - data[:, s + base[0] : s + base[1]].mean(axis=1)
        for s in events
    ]
    return float(np.mean(vals) * 1e6)


ERP_VARIANTS = {
    "baseline_includes_stimulus": ((-50, 1), ERP_MEAS),
    "measurement_includes_500ms": ((-50, 0), (75, 126)),
    "measurement_off_by_one_late": ((-50, 0), (76, 126)),
    "baseline_100ms": ((-25, 0), ERP_MEAS),
    "no_baseline": ((0, 0), ERP_MEAS),
}


def erp_discriminability(n_cases: int = 200, seed: int = 0) -> dict[str, dict[str, float]]:
    """Fraction of random 20-trial, 3-channel conditions where each variant misses the 0.001 µV tolerance."""
    rng = np.random.default_rng(seed)
    hits = {name: [] for name in ERP_VARIANTS}
    for _ in range(n_cases):
        events = [100 + 300 * k for k in range(20)]
        data = rng.normal(0, rng.uniform(2e-6, 15e-6), (3, 100 + 300 * 20 + 300))
        data += rng.normal(0, 20e-6, (3, 1))
        ref = _erp_mean(data, events, (-ERP_PRE, 0), ERP_MEAS)
        for name, (base, meas) in ERP_VARIANTS.items():
            if base == (0, 0):
                got = float(np.mean([data[:, s + meas[0] : s + meas[1]].mean(axis=1) for s in events]) * 1e6)
            else:
                got = _erp_mean(data, events, base, meas)
            hits[name].append(abs(got - ref) > UV_ATOL)
    return {name: {"detected_fraction": float(np.mean(v))} for name, v in hits.items()}
