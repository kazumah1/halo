"""Validated metadata and byte-identical recording reads."""

import hashlib
import io
import re
from pathlib import Path

import numpy as np

from projects.eeg.contracts.records import PublicCase


def load_public_case(root: Path, task_id: str) -> PublicCase:
    """Load and validate the public case directory, including its recording."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", task_id):
        raise ValueError("invalid task ID")
    directory = root / task_id
    manifest = directory / "case.json"
    if directory.is_symlink() or manifest.is_symlink():
        raise ValueError("public case storage must not use symlinks")
    case = PublicCase.model_validate_json(manifest.read_bytes())
    if case.task_id != task_id:
        raise ValueError("manifest task ID differs from requested ID")
    load_signal(root, case)
    return case


def load_signal(root: Path, case: PublicCase) -> np.ndarray:
    """Return a read-only float64 array after verifying the exact saved bytes."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", case.task_id):
        raise ValueError("invalid task ID")
    directory = root / case.task_id
    path = directory / "signal.npy"
    if directory.is_symlink() or path.is_symlink():
        raise ValueError("public signal storage must not use symlinks")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != case.input_digest:
        raise ValueError("signal digest mismatch")
    if not raw.startswith(b"\x93NUMPY"):
        raise ValueError("signal must be an NPY array")
    signal = np.load(io.BytesIO(raw), allow_pickle=False)
    if signal.dtype != np.float64 or signal.shape != tuple(case.shape):
        raise ValueError("signal must match the declared float64 channel/sample axes")
    signal.flags.writeable = False
    return signal
