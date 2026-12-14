"""Cross-check ds006018 channel scaling, markers, reference, QC and window means via MNE."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt

from projects.eeg.lab.external_erp import source, verify_sources


def _timed_events(raw):
    markers, _ = mne.events_from_annotations(raw, verbose=False)
    experimental = np.flatnonzero(markers[:, 2] < 100)[10:]
    events = []
    for i in experimental:
        sample, _, code = markers[i]
        if i + 1 < len(markers):
            response, _, accuracy = markers[i + 1]
            if accuracy == 201 and 110 <= response - sample <= 510:
                events.append([sample + 10, 0, 1 if code in {11, 22, 33, 44, 55} else 2])
    return np.array(events)


def _crosscheck(header, rows):
    raw = mne.io.read_raw_brainvision(header, preload=True, verbose=False)
    if raw.info["sfreq"] != 500 or len(rows) != 12:
        raise ValueError("Unexpected signal sampling rate or row count")
    events = _timed_events(raw)
    raw.set_channel_types({"LM": "eeg", "RM": "eeg", "VER": "eeg"}, verbose=False)
    raw.add_reference_channels(["Cz"])
    raw.set_eeg_reference(["LM", "RM"], verbose=False)
    mne.set_bipolar_reference(raw, "VER", "Fp2", ch_name="vEOG", copy=False, verbose=False)
    raw.set_channel_types({"vEOG": "eog"}, verbose=False)
    raw.pick(["Cz", "Pz", "Fz", "vEOG"])
    sos = butter(2, [0.1, 30], btype="bandpass", fs=500, output="sos")
    raw.apply_function(lambda trace: sosfiltfilt(sos, trace), channel_wise=True, picks="all")
    for site in ("Cz", "Pz", "Fz"):
        epochs = mne.Epochs(
            raw,
            events,
            {"target": 1, "standard": 2},
            tmin=-0.2,
            tmax=0.798,
            baseline=(-0.2, -0.002),
            picks=[site, "vEOG"],
            preload=True,
            reject={"eeg": 100e-6, "eog": 100e-6},
            flat={"eeg": 0.5e-6},
            verbose=False,
        )
        for condition in ("target", "standard"):
            erp = epochs[condition].average(picks=[site])
            for window, start, stop in (("300-600ms", 0.3, 0.598), ("100-200ms", 0.1, 0.198)):
                value = round(float(erp.copy().crop(start, stop).data.mean() * 1e6), 1)
                if {
                    "site": site,
                    "condition": condition,
                    "feature": window,
                    "n": erp.nave,
                    "value": value,
                } not in rows:
                    raise ValueError(
                        f"Disagreement for {header.stem} at {value} with {erp.nave}, {site}, {condition}, {window}"
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    args = parser.parse_args()
    verify_sources(args.root)
    cases = [json.loads(line) for line in args.cases.read_text().splitlines()]
    if len(cases) != 48:
        raise ValueError("Expected 24 pairs")
    for slot in range(24):
        a, b = cases[slot * 2 : slot * 2 + 2]
        if a["rows"] != b["rows"]:
            raise ValueError("Pair members must have identical measurements")
        _crosscheck(source(args.root, slot, "eeg.vhdr"), a["rows"])


if __name__ == "__main__":
    main()
