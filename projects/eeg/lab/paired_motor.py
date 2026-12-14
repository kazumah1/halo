"""Convert verified local imagery runs to paired 8–13 Hz linear power epochs in µV²."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, periodogram, sosfiltfilt

from projects.eeg.lab import motor


def _epochs(signal, rate, cues, offset):
    filtered = sosfiltfilt(butter(4, [1, 40], btype="bandpass", fs=rate, output="sos"), signal, axis=-1)
    width = 2 * rate
    for trial, (onset, duration, cue) in enumerate(cues, offset + 1):
        start = onset + rate // 2
        if onset < width or duration < 2.5 or start + width > filtered.shape[1]:
            continue
        windows = np.stack((filtered[:, onset - width : onset], filtered[:, start : start + width]))
        ranges = np.ptp(windows, axis=-1)
        freq, psd = periodogram(windows, fs=rate, window="hamming")
        power = (rate / width) * psd[..., (freq >= 8) & (freq < 13)].sum(axis=-1)
        if not np.isfinite(power).all() or not np.isfinite(ranges).all():
            raise ValueError("Non-finite motor epoch")
        for i, site in enumerate(motor.SITES):
            baseline, response = power[:, i]
            if baseline > 0 and ranges[:, i].min() >= 0.5:
                yield cue, site, trial, float(baseline), float(response), float(ranges[:, i].max())


def rows(root: Path) -> list:
    """Number cues across runs per person. Leave artifact limits and trial minimums to the query."""
    table = []
    for paths in motor.recordings(root, False):
        person = paths[0].stem.split("R")[0]
        before = len(table)
        offset = 0
        for path in paths:
            signal, rate, cues = motor.read_run(path)
            table.extend((person, *epoch) for epoch in _epochs(signal, rate, cues, offset))
            offset += len(cues)
        if len(table) == before:
            raise ValueError(f"No valid epoch to represent {person}")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    sys.stdout.write(json.dumps(rows(parser.parse_args().root), separators=(",", ":"), allow_nan=False) + "\n")
