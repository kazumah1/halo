"""Independently compare both motor tables with MNE events and an explicit Fourier sum."""

import argparse
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt

from projects.eeg.lab.motor import read_run, recordings


def check_subject(paths, average_reference, rows):
    values = defaultdict(list)
    for path in paths:
        raw = mne.io.read_raw_edf(path, verbose=False, preload=True)
        if average_reference:
            raw.set_eeg_reference("average", verbose=False)
        signal = raw.get_data(picks=["C3..", "C4..", "Cz.."]) * 1e6
        events, ids = mne.events_from_annotations(raw, verbose=False)
        hand = {ids["T1"]: "left", ids["T2"]: "right"}
        trials = [(sample, hand[code]) for sample, _, code in events if code in hand]
        x, rate, cues = read_run(path, average_reference=average_reference)
        np.testing.assert_allclose(signal, x, rtol=1e-12, atol=1e-10)
        if raw.info["sfreq"] != rate or trials != [(k, c) for k, _, c in cues]:
            raise ValueError(f"Event or sampling disagreement on {path.name}")
        filtered = sosfiltfilt(butter(4, [1, 40], btype="bandpass", fs=rate, output="sos"), signal)
        taper = np.hamming(rate * 2 + 1)[:-1]
        for sample, cue in trials:
            epoch = filtered[:, sample + rate // 2 : sample + 5 * rate // 2]
            if epoch.shape != (3, 2 * rate):
                raise ValueError("Unexpected truncated trial")
            for site, y in zip(("C3", "C4", "Cz"), epoch, strict=True):
                if 0.5 <= np.ptp(y) <= 150:
                    spectrum = np.fft.rfft((y - y.mean()) * taper)
                    power = 2 * np.abs(spectrum) ** 2 / (len(y) * np.dot(taper, taper))
                    for lo, hi in ((8, 13), (15, 25)):
                        values[cue, site, f"{lo}-{hi}Hz"].append(power[2 * lo : 2 * hi].sum())
    for cue, site, band in product(("left", "right"), ("C3", "C4", "Cz"), ("8-13Hz", "15-25Hz")):
        cell = values[cue, site, band]
        value = round(float(10 * np.log10(np.mean(cell))), 1) if cell else None
        if {"condition": cue, "site": site, "feature": band, "n": len(cell), "value": value} not in rows:
            raise ValueError(f"Disagreement on {paths[0].stem} {cue} {site} {band}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    for average_reference, name in ((False, "motor.jsonl"), (True, "motor_car.jsonl")):
        cases = [json.loads(line) for line in (args.root / name).read_text().splitlines()]
        if len(cases) != 48:
            raise ValueError("Expected 24 participants in each panel")
        for slot, paths in enumerate(recordings(args.root, download=False)):
            a, b = cases[2 * slot : 2 * slot + 2]
            if a["rows"] != b["rows"] or len(a["rows"]) != 12:
                raise ValueError("Expected a shared 12-row table per participant")
            check_subject(paths, average_reference, a["rows"])


if __name__ == "__main__":
    main()
