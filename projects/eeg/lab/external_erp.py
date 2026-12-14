"""Rebuild the visual oddball transfer panel from local OpenNeuro ds006018 v1.2.2 files."""

import argparse
import csv
import json
import random
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

SOURCE_SHA256 = "a00ba4cd5eab2233f266ed45ff8318d26c5bcb6b22b6f40f26b8e5eaac8cea32"
SUFFIXES = ("eeg.eeg", "eeg.vhdr", "eeg.vmrk", "eeg.json", "events.tsv", "events.json")
SITES = ("Cz", "Pz", "Fz")
CONDITIONS = ("target", "standard")


def source(root: Path, slot: int, suffix: str) -> Path:
    name = f"sub-{slot + 1:03d}"
    return root / name / "eeg" / f"{name}_task-visualoddball_{suffix}"


def verify_sources(root: Path) -> None:
    files = (source(root, slot, suffix) for slot in range(24) for suffix in SUFFIXES)
    hashes = {f.relative_to(root).as_posix(): sha256(f.read_bytes()).hexdigest() for f in files}
    if sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Source checksum mismatch. Restore the 24 visual oddball recordings from ds006018 v1.2.2.")


def trials(events):
    """Take the experimental blocks, apply the 20 ms display correction and require a timely correct response."""
    stimuli = [(i, int(row["value"][2:])) for i, row in enumerate(events) if row["value"].startswith("S ")]
    expected = {10 * block + letter: 8 for block in range(1, 6) for letter in range(1, 6)}
    if len(stimuli) != 210 or Counter(code for _, code in stimuli[-200:]) != expected:
        raise ValueError("Expected 10 preliminary stimuli followed by the 200 balanced experimental trials")
    for i, code in stimuli[-200:]:
        onset = int(events[i]["sample"]) + 10
        if (
            i + 1 < len(events)
            and events[i + 1]["value"] == "S201"
            and 100 <= int(events[i + 1]["sample"]) - onset <= 500
        ):
            yield onset, "target" if code // 10 == code % 10 else "standard"


def _signals(root, slot):
    # File digest fixes the BrainVision channel map, multiplexing, resolution and 500 Hz sampling.
    data = np.memmap(source(root, slot, "eeg.eeg"), dtype="<f4", mode="r").reshape(-1, 31)
    fz, lm, pz, rm, ver, fp2 = data[:, [1, 9, 12, 20, 25, 30]].T.astype(np.float64) * 0.0488281
    # The acquisition reference Cz is zero before changing reference.
    ref = (lm + rm) / 2
    channels = np.stack((-ref, pz - ref, fz - ref, ver - fp2))
    if not np.isfinite(channels).all():
        raise ValueError("Nonfinite input to the continuous bandpass filter")
    return sosfiltfilt(butter(2, [0.1, 30], btype="bandpass", fs=500, output="sos"), channels)


def measurements(channels, responses):
    """Return one summary per condition, measurement window and electrode in microvolts."""
    kept = {condition: [[] for _ in SITES] for condition in CONDITIONS}
    for onset, condition in responses:
        if onset < 100 or onset + 400 > channels.shape[1]:
            continue
        epoch = channels[:, onset - 100 : onset + 400]
        ranges = np.ptp(epoch, axis=1)
        if ranges[-1] > 100:
            continue
        for i, trace in enumerate(epoch[:-1]):
            if 0.5 <= ranges[i] <= 100:
                kept[condition][i].append(trace - trace[:100].mean())
    rows = []
    for condition, sites in kept.items():
        for site, accepted in zip(SITES, sites, strict=True):
            if not accepted:
                raise ValueError(f"No accepted epochs for {condition} at {site}. Cannot supply a numeric measurement.")
            waveform = np.mean(accepted, axis=0)
            for feature, start, end in (("100-200ms", 150, 200), ("300-600ms", 250, 400)):
                rows.append(
                    {
                        "condition": condition,
                        "site": site,
                        "feature": feature,
                        "n": len(accepted),
                        "value": round(float(waveform[start:end].mean()), 1),
                    }
                )
    return rows


def requests(slot, rows):
    ordered = list(rows)
    random.Random(60400 + slot).shuffle(ordered)
    first, second = CONDITIONS if slot % 2 == 0 else CONDITIONS[::-1]
    minimum = (20, 30, 34)[slot // 2 % 3]
    margin = (0.5, 2.0, 4.0, 6.0)[slot // 6]
    pair = f"visual-{slot + 1:02d}"
    for variant, (area, sites) in enumerate((("Pz alone", ["Pz"]), ("the equal average of Cz and Pz", ["Cz", "Pz"]))):
        question = (
            f"For this letter oddball, use {area}. Compute {first} minus {second} in the 300–600 ms "
            f"mean voltage window. Require at least {minimum} accepted trials at every selected site "
            f"in each condition. Treat differences up to ±{margin:g} µV as within the margin."
        )
        yield {
            "id": f"{pair}-{variant}",
            "pair": pair,
            "family": "erp",
            "question": question,
            "rows": ordered,
            "first": first,
            "second": second,
            "sites": sites,
            "feature": "300-600ms",
            "minimum": minimum,
            "margin": margin,
        }


def build(root):
    verify_sources(root)
    for slot in range(24):
        with source(root, slot, "events.tsv").open() as stream:
            events = list(csv.DictReader(stream, delimiter="\t"))
        yield from requests(slot, measurements(_signals(root, slot), trials(events)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    encoded = "".join(json.dumps(case, sort_keys=True, allow_nan=False) + "\n" for case in build(args.root))
    with args.output.open("x") as out:
        out.write(encoded)


if __name__ == "__main__":
    main()
