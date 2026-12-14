"""Fixed PhysioNet hand imagery runs, per-site power and matched motor questions."""

import argparse
import json
import random
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.signal import butter, periodogram, sosfiltfilt

from projects.eeg.transfer_study.fetch import get

CHECKSUMS = "7f5d16957d8ee7bce86cc7ccba0e5994f63f33781607eb3f838392d49311a208"
RUNS = (4, 8, 12)
SITES = ("C3", "C4", "Cz")
CUES = ("left", "right")
BANDS = (("8-13Hz", 8, 13), ("15-25Hz", 15, 25))


def recordings(root, download):
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = root / "hashes"
    if download and not manifest.exists():
        get("SHA256SUMS.txt", manifest)
    if sha256(manifest.read_bytes()).hexdigest() != CHECKSUMS:
        raise ValueError("Restore the PhysioNet EEGMMIDB v1.0.0 checksum list")
    hashes = {p.removeprefix("./"): h for h, p in (line.split() for line in manifest.read_text().splitlines())}
    for subject in range(86, 110):
        paths = []
        for run in RUNS:
            path = root / f"S{subject:03d}R{run:02d}.edf"
            key = f"S{subject:03d}/{path.name}"
            if download and not path.exists():
                partial = path.with_suffix(".part")
                get(key, partial)
                if sha256(partial.read_bytes()).hexdigest() != hashes[key]:
                    raise ValueError(f"Download checksum mismatch for {key}")
                partial.replace(path)
            if sha256(path.read_bytes()).hexdigest() != hashes[key]:
                raise ValueError(f"Recording checksum mismatch for {key}")
            paths.append(path)
        yield paths


def read_run(path, *, average_reference=False):
    """Read only the pinned EDF+C layout with one-second records and unit gain in µV."""
    data = path.read_bytes()
    count = int(data[236:244])
    if (int(data[184:192]), data[192:197], int(data[244:252]), int(data[252:256])) != (16896, b"EDF+C", 1, 65):
        raise ValueError("Unexpected EDF+ headers")

    def field(offset, width=8):
        return np.frombuffer(data, f"S{width}", 65, 256 + offset * 65).astype(str).tolist()

    names = [s.strip().rstrip(".") for s in field(0, 16)]
    picks = [names.index(site) for site in SITES]
    samples = list(map(int, field(216)))
    rate = samples[0]
    if (
        names[-1] != "EDF Annotations"
        or rate not in (128, 160)
        or samples != [rate] * 64 + [rate // 2]
        or any(unit.strip() != "uV" for unit in field(96)[:64])
        or field(104) != field(120)
        or field(112) != field(128)
    ):
        raise ValueError("Unexpected sampling rate, annotations or physical calibration")
    records = np.frombuffer(data, "<i2", offset=16896).reshape(count, sum(samples))
    full = records[:, : 64 * rate].reshape(count, 64, rate)
    signal = full[:, picks].astype(float)
    if average_reference:
        signal -= full.mean(axis=1, keepdims=True)
    signal = signal.transpose(1, 0, 2).reshape(3, -1)
    annotations = records[:, 64 * rate :].tobytes()
    events = re.findall(rb"\+([\d.]+)\x15([\d.]+)\x14T([012])\x14", annotations)
    if len(events) != annotations.count(b"\x14T") or not events:
        raise ValueError("Unexpected EDF+ events")
    cues = [(round(float(t) * rate), float(d), CUES[int(c) - 1]) for t, d, c in events if c != b"0"]
    return signal, rate, cues


def epochs(signal, rate, cues):
    filtered = sosfiltfilt(butter(4, [1, 40], btype="bandpass", fs=rate, output="sos"), signal, axis=-1)
    for onset, duration, cue in cues:
        start = onset + rate // 2
        stop = start + 2 * rate
        if onset < 0 or duration < 2.5 or stop > signal.shape[1]:
            continue
        trial = filtered[:, start:stop]
        freq, psd = periodogram(trial, fs=rate, window="hamming")
        ranges = np.ptp(trial, axis=-1)
        for i, site in enumerate(SITES):
            if 0.5 <= ranges[i] <= 150:
                for name, lo, hi in BANDS:
                    yield (cue, site, name), 0.5 * psd[i, (freq >= lo) & (freq < hi)].sum()


def measurements(runs):
    cells = {(cue, site, band): [] for cue in CUES for site in SITES for band, _, _ in BANDS}
    observed = set()
    for run in runs:
        observed.update(cue for _, _, cue in run[2])
        for key, power in epochs(*run):
            cells[key].append(power)
    if observed != set(CUES):
        raise ValueError("Missing imagery cue condition")
    for (cue, site, band), values in cells.items():
        if values and (not np.isfinite(values).all() or np.mean(values) <= 0):
            raise ValueError(f"Unreportable band power at {cue} {site} {band}")
        value = round(float(10 * np.log10(np.mean(values))), 1) if values else None
        yield {"condition": cue, "site": site, "feature": band, "n": len(values), "value": value}


def requests(slot, rows):
    table = list(rows)
    random.Random(129400 + slot).shuffle(table)
    first, second = CUES if slot % 2 == 0 else CUES[::-1]
    site = SITES[slot // 2 % 2]
    minimum = (10, 18, 22)[slot // 4 % 3]
    margin = (0.2, 1.0)[slot // 12]
    pair = f"motor-{slot + 1:02d}"
    for variant, (region, sites) in enumerate((("C3 and C4 equally", ["C3", "C4"]), (f"{site} only", [site]))):
        question = (
            f"For imagined fist movements, use {region}. Treat the {second} cue as the reference for the "
            f"{first} cue in 8-13Hz log power. Report the change in dB. Each selected electrode needs "
            f"at least {minimum} usable trials in each cue condition. Count changes of up to ±{margin:g} dB as within."
        )
        yield {
            "id": f"{pair}-{variant}",
            "pair": pair,
            "family": "mu",
            "question": question,
            "rows": table,
            "first": first,
            "second": second,
            "sites": sites,
            "feature": "8-13Hz",
            "minimum": minimum,
            "margin": margin,
        }


def build(root, download=False, *, average_reference=False):
    for slot, paths in enumerate(recordings(root, download)):
        rows = measurements(read_run(path, average_reference=average_reference) for path in paths)
        yield from requests(slot, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--average-reference", action="store_true")
    args = parser.parse_args()
    payload = "".join(
        json.dumps(case, sort_keys=True, allow_nan=False) + "\n"
        for case in build(args.root, args.download, average_reference=args.average_reference)
    )
    with args.output.open("x") as stream:
        stream.write(payload)
