"""Assess fixed QC coverage across subjects and protocols, without model inference."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from projects.eeg.transfer_study.real import MAP, read, welch_check


def assess(n_subjects=109):
    src = Path("hashes").read_text().splitlines()
    hashes = {p.removeprefix("./"): s for s, p in (line.split() for line in src)}
    sos = butter(4, [1, 40], btype="bandpass", fs=160, output="sos")
    rows = []
    exclusions = {}
    for i in range(1, n_subjects + 1):
        try:
            raw = np.stack([read(i, run, hashes) for run in MAP])
        except ValueError as exc:
            if not str(exc).startswith(("Review source", "Unexpected channel")):
                raise
            exclusions[i] = str(exc)
            continue
        for panel, signals in [("real", raw), ("filtered", sosfiltfilt(sos, raw, axis=-1))]:
            converted = resample_poly(signals, 25, 16, axis=-1, window=("kaiser", 5.0), padtype="constant")
            for roi, k in [("occipital2", 2), ("posterior4", 4)]:
                for minimum in (10, 20):
                    rows.append(
                        {
                            "subject": i,
                            "panel": panel,
                            "roi": roi,
                            "minimum": minimum,
                            "native": welch_check(signals[:, :k], 160, minimum),
                            "converted": welch_check(converted[:, :k], 250, minimum),
                        }
                    )
    return {"participants": n_subjects, "excluded": exclusions, "conditions": rows}


if __name__ == "__main__":
    json.dump(assess(), sys.stdout, allow_nan=False, sort_keys=True)
    sys.stdout.write("\n")
