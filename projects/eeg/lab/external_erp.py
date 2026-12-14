"""Rebuild the paired oddball transfer panels from local OpenNeuro ds006018 v1.2.2 files."""

import argparse
import csv
import json
import random
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

VISUAL_HASH = "a00ba4cd5eab2233f266ed45ff8318d26c5bcb6b22b6f40f26b8e5eaac8cea32"
AUDITORY_HASH = "9063d9ded68fdeec868c2451a9c8e83aceb11a1862facc797192e312167468b5"
SUFFIXES = ("eeg.eeg", "eeg.vhdr", "eeg.vmrk", "eeg.json", "events.tsv", "events.json")
VISUAL_WINDOWS = (("100-200ms", 150, 200), ("300-600ms", 250, 400))
# At 500 Hz, half-open [125, 225) ms includes sample offsets 63 through 112.
AUDITORY_WINDOWS = (("125-225ms", 163, 213), ("250-350ms", 225, 275))


def source(root: Path, slot: int, suffix: str, auditory=False) -> Path:
    name = f"sub-{slot + (25 if auditory else 1):03d}"
    task = "auditoryoddball" if auditory else "visualoddball"
    return root / name / "eeg" / f"{name}_task-{task}_{suffix}"


def verify_sources(root: Path, auditory=False) -> None:
    files = (source(root, slot, suffix, auditory) for slot in range(24) for suffix in SUFFIXES)
    hashes = {f.relative_to(root).as_posix(): sha256(f.read_bytes()).hexdigest() for f in files}
    if sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != (AUDITORY_HASH if auditory else VISUAL_HASH):
        raise ValueError("Source checksum mismatch. Restore the requested 24 oddball recordings from ds006018 v1.2.2.")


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


def tones(events):
    """Skip habituation and present every coded test tone, without a behavioral response criterion."""
    codes = Counter(row["value"] for row in events)
    if codes["S180"] != 15 or codes["S 70"] != 70 or not 263 <= codes["S 80"] <= 265:
        raise ValueError("Expected 15 preliminary tones, 70 deviants and 263–265 standards")
    for row in events:
        if row["value"] in ("S 70", "S 80"):
            yield int(row["sample"]) + 10, "rare" if row["value"] == "S 70" else "frequent"


def _signals(root, slot, auditory):
    # File digest fixes the BrainVision channel map, multiplexing, resolution and 500 Hz sampling.
    data = np.memmap(source(root, slot, "eeg.eeg", auditory), dtype="<f4", mode="r").reshape(-1, 31)
    fz, fc1, lm, pz, rm, ver, fc2, fp2 = data[:, [1, 6, 9, 12, 20, 25, 27, 30]].T.astype(np.float64) * 0.0488281
    # The acquisition reference Cz is zero before changing reference.
    ref = (lm + rm) / 2
    sites = (fz - ref, fc1 - ref, fc2 - ref) if auditory else (-ref, pz - ref, fz - ref)
    channels = np.stack((*sites, ver - fp2))
    if not np.isfinite(channels).all():
        raise ValueError("Nonfinite input to the continuous bandpass filter")
    return sosfiltfilt(butter(2, [0.1, 30], btype="bandpass", fs=500, output="sos"), channels)


def measurements(channels, responses, auditory=False):
    """Return one summary per condition, measurement window and electrode in microvolts."""
    conditions = ("rare", "frequent") if auditory else ("target", "standard")
    names = ("Fz", "FC1", "FC2") if auditory else ("Cz", "Pz", "Fz")
    windows = AUDITORY_WINDOWS if auditory else VISUAL_WINDOWS
    post = 200 if auditory else 400
    kept = {condition: [[] for _ in names] for condition in conditions}
    for onset, condition in responses:
        if onset < 100 or onset + post > channels.shape[1]:
            continue
        epoch = channels[:, onset - 100 : onset + post]
        ranges = np.ptp(epoch, axis=1)
        if ranges[-1] > 100:
            continue
        for i, trace in enumerate(epoch[:-1]):
            if 0.5 <= ranges[i] <= 100:
                kept[condition][i].append(trace - trace[:100].mean())
    rows = []
    for condition, sites in kept.items():
        for site, accepted in zip(names, sites, strict=True):
            if not accepted:
                raise ValueError(f"No accepted epochs for {condition} at {site}. Cannot supply a numeric measurement.")
            waveform = np.mean(accepted, axis=0)
            for feature, start, end in windows:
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
    first, second = ("target", "standard") if slot % 2 == 0 else ("standard", "target")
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


def reversals(slot, rows):
    ordered = list(rows)
    random.Random(70500 + slot).shuffle(ordered)
    minimum = (20, 35, 50)[slot // 2 % 3]
    margin = (0.25, 0.5, 1.0, 2.0)[slot // 6]
    area, sites = ("Fz", ["Fz"]) if slot % 2 == 0 else ("the mean of FC1 and FC2", ["FC1", "FC2"])
    pair = f"auditory-{slot + 1:02d}"
    for variant, (first, second) in enumerate((("rare", "frequent"), ("frequent", "rare"))):
        question = (
            f"At {area}, how does the mean voltage from 125 to 225 ms differ between tones? "
            f"Subtract the {second} response from the {first} response. "
            f"Use a symmetric {margin:g} µV margin. Each tone at each requested electrode needs "
            f"{minimum} or more accepted epochs."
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
            "feature": "125-225ms",
            "minimum": minimum,
            "margin": margin,
        }


def build(root, auditory=False):
    verify_sources(root, auditory)
    select, pair = (tones, reversals) if auditory else (trials, requests)
    for slot in range(24):
        with source(root, slot, "events.tsv", auditory).open() as stream:
            events = list(csv.DictReader(stream, delimiter="\t"))
        yield from pair(slot, measurements(_signals(root, slot, auditory), select(events), auditory))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--auditory", action="store_true")
    args = parser.parse_args()
    encoded = "".join(
        json.dumps(case, sort_keys=True, allow_nan=False) + "\n" for case in build(args.root, args.auditory)
    )
    with args.output.open("x") as out:
        out.write(encoded)


if __name__ == "__main__":
    main()
