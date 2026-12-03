"""Generate two analytical tasks backed by the same coherent alpha recording."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from projects.eeg.contracts.records import PublicCase


def build_spectral_fixture(root: Path) -> None:
    wave = np.sin(2 * np.pi * 10 * np.arange(500) / 250)
    trace = np.concatenate([np.tile(20e-6 * wave, 10), np.tile(10e-6 * wave, 10)])
    signal = np.tile(trace, (4, 1))
    for task_id, goal in (
        ("alpha_forward", "Compare eyes-closed relative to eyes-open posterior alpha power."),
        ("alpha_reverse", "Compare eyes-open relative to eyes-closed posterior alpha power."),
    ):
        directory = root / task_id
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "signal.npy"
        np.save(path, signal, allow_pickle=False)
        case = PublicCase(
            schema_version="eeg_v0",
            registry_version="eeg_v0",
            task_id=task_id,
            family="alpha_compare",
            goal=goal,
            recording_handle=f"rec-{task_id}",
            input_digest=hashlib.sha256(path.read_bytes()).hexdigest(),
            shape=list(signal.shape),
            sampling_rate=250,
            units="V",
            channel_names=["O1", "O2", "P3", "P4"],
            channel_types=["eeg"] * 4,
            reference="synthetic-as-stored",
            condition_map={"C1": "eyes_closed", "C2": "eyes_open"},
            spans=[{"start": 0, "end": 5000, "code": "C1"}, {"start": 5000, "end": 10000, "code": "C2"}],
        )
        (directory / "case.json").write_text(case.model_dump_json(indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build_spectral_fixture(parser.parse_args().root)
