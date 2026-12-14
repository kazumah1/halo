"""Pinned first-minute BrainVision slices from the GWDG MPI-LEMON distribution."""

import re
import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np

URL = "https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/EEG_MPILMBB_LEMON/EEG_Raw_BIDS_ID"
SUBJECTS = tuple(
    f"sub-01{i:04d}"
    for i in (2, 3, 4, 5, 6, 7, 10, 12, 15, 16, 17, 19, 20, 21, 22, 23, 24, 26, 27, 28, 29, 30, 31, 32)
)
SITES = ("O1", "O2", "P3", "P4")
CODES = ("S200", "S210")
RATE = 2500
SAMPLES = RATE * 60
CHANNELS = 62
SOURCE_DIGEST = "8afd56a8f9c93259d2d146496209d53d5049d394e0e2e643b5ff0903d4975855"


def starts(markers: str) -> tuple[int, int]:
    """Convert the first two complete, opposite 30-trigger blocks to zero-based EO, EC starts."""
    events = [
        (code, int(position) - 1)
        for code, position in re.findall(r"^Mk\d+=Stimulus,(S2[01]0),(\d+),1,0\s*$", markers, re.MULTILINE)
    ]
    if len(events) < 61 or {events[0][0], events[30][0]} != set(CODES):
        raise ValueError("Missing first eyes-open or eyes-closed block")
    offsets = {}
    for i in (0, 30):
        code, start = events[i]
        block = events[i : i + 30]
        if (
            start < 0
            or any(c != code for c, _ in block)
            or any(abs(b[1] - a[1] - 2 * RATE) > 3 for a, b in zip(block, block[1:], strict=False))
            or events[i + 30][1] < start + SAMPLES
        ):
            raise ValueError("Incomplete or overlapping LEMON block")
        offsets[code] = start
    return offsets[CODES[0]], offsets[CODES[1]]


def read_minute(prefix: Path, offsets: tuple[int, int]) -> np.ndarray:
    """Return 2 conditions × 4 channels × 150000 samples in volts at the stored reference."""
    header = prefix.with_suffix(".vhdr").read_text().splitlines()
    # One archived header retains the acquisition filename. Read only the hash-pinned sibling files.
    stem = "Untitled" if prefix.name == "sub-010020" else prefix.name
    required = (
        "DataFormat=BINARY",
        "DataOrientation=MULTIPLEXED",
        "BinaryFormat=INT_16",
        f"SamplingInterval={1_000_000 // RATE}",
        f"NumberOfChannels={CHANNELS}",
        f"DataFile={stem}.eeg",
        f"MarkerFile={stem}.vmrk",
    )
    if not all(item in header for item in required):
        raise ValueError("Unexpected BrainVision format or source file")
    indices = []
    for site in SITES:
        channels = [line for line in header if re.fullmatch(rf"Ch\d+={site},,0\.1,µV", line)]
        if len(channels) != 1:
            raise ValueError(f"Missing or ambiguous {site} calibration")
        indices.append(int(channels[0].split("=")[0][2:]) - 1)
    data = np.memmap(prefix.with_suffix(".eeg"), dtype="<i2", mode="r").reshape(-1, CHANNELS)
    if len(data) != max(offsets) + SAMPLES or min(offsets) < 0 or abs(offsets[1] - offsets[0]) < SAMPLES:
        raise ValueError("Signal does not match the required block boundaries")
    return np.stack([data[i : i + SAMPLES, indices].T for i in offsets]) * 1e-7


def _fetch(path: Path, size: int | None):
    partial = path.with_suffix(path.suffix + ".partial")
    args = ["--range", f"0-{size - 1}", "--max-filesize", str(size)] if size else []
    url = f"{URL}/{path.stem}/RSEEG/{path.name}"
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "180", *args, url, "-o", str(partial)], check=True)
    if size and partial.stat().st_size != size:
        raise ValueError(f"Wrong number of bytes for {path.name}")
    partial.replace(path)


def sources(root: Path, download: bool = False):
    """Verify cached source bytes against the complete recording list before computing outcomes."""
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    records = []
    digest = sha256()
    for subject in SUBJECTS:
        prefix = root / subject
        hashes = {}
        for suffix in (".vhdr", ".vmrk", ".eeg"):
            path = prefix.with_suffix(suffix)
            if suffix == ".eeg":
                offsets = starts(prefix.with_suffix(".vmrk").read_text())
                size = (max(offsets) + SAMPLES) * CHANNELS * 2
            else:
                size = None
            if download and not path.exists():
                _fetch(path, size)
            hashes[path.name] = sha256(path.read_bytes()).hexdigest()
            digest.update(f"{hashes[path.name]}  {path.name}\n".encode())
        records.append({"subject": subject, "starts": offsets, "sha256": hashes})
    if digest.hexdigest() != SOURCE_DIGEST:
        raise ValueError(f"Source snapshot mismatch ({digest.hexdigest()})")
    return records
