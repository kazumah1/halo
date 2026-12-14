"""Independent LEMON spectral checks and per-electrode summaries for table tasks."""

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt, welch

from projects.eeg.transfer_study.lemon_source import RATE, SITES

LABELS = ("eyes_open", "eyes_closed")
BANDS = (("alpha_db", 8, 13), ("beta_db", 13, 30), ("low_alpha_db", 8, 10), ("high_alpha_db", 10, 12))


def convert(data):
    filtered = sosfiltfilt(butter(4, [1, 40], btype="bandpass", fs=RATE, output="sos"), data, axis=-1)
    converted = resample_poly(filtered, 1, RATE // 250, axis=-1, window=("kaiser", 5.0), padtype="constant")
    if converted.shape != (2, 4, 15000) or not np.isfinite(converted).all():
        raise ValueError("Unexpected conversion shape or values")
    return filtered, converted


def _powers(data, rate):
    windows = data.reshape(2, len(SITES), 30, 2 * rate) * 1e6
    ranges = np.ptp(windows, axis=-1)
    valid = (ranges >= 0.5) & (ranges <= 150)
    freq, psd = welch(windows, fs=rate, window="hamming", nperseg=2 * rate, noverlap=0)
    return valid, {key: 0.5 * psd[..., (freq >= lo) & (freq < hi)].sum(axis=-1) for key, lo, hi in BANDS}


def contrast(data, rate, channels, minimum):
    valid, powers = _powers(data, rate)
    clean = valid[:, :channels].all(axis=1)
    counts = clean.sum(axis=1).tolist()
    result = {"clean_windows": counts, "db": None}
    if min(counts) >= max(minimum, 15):
        opened, closed = [powers["alpha_db"][i, :channels, mask].mean() for i, mask in enumerate(clean)]
        if min(opened, closed) >= 1e-6:
            result["db"] = float(10 * np.log10(closed / opened))
    return result


def site_summary(converted):
    """Per-site QC is independent of the joint regional mask in the alpha workflow."""
    valid, powers = _powers(converted, 250)
    sites = {}
    for ch, site in enumerate(SITES):
        sites[site] = {}
        for i, label in enumerate(LABELS):
            mask = valid[i, ch]
            row = {"clean_windows": int(mask.sum())}
            for key, values in powers.items():
                power = values[i, ch, mask].mean() if mask.any() else 0.0
                row[key] = float(10 * np.log10(power)) if power >= 1e-6 else None
            sites[site][label] = row
    return sites
