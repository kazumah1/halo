"""PhysioNet EEGMMIDB v1.0.0 baseline conversion. Keep raw samples outside the release."""

import json
from hashlib import sha256
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt, welch

from projects.eeg.contracts.records import AnalysisPlan, PublicCase, VerifierSpec
from projects.eeg.evaluation.trajectory_audit import stated_minimum
from projects.eeg.generation.cases import build_signal_fingerprint
from projects.eeg.halo.bundle import build_pilot_bundle
from projects.eeg.halo.freeze import freeze_development
from projects.eeg.reference.adapter import reference_result

BASE = "1564bb978c295712e18b71fe97e1e51ec980d84d"
NAMES = ["O1", "O2", "P3", "P4"]
MAP = {"R01": "eyes_open", "R02": "eyes_closed"}


def welch_check(data, rate, minimum):
    powers = []
    counts = []
    for run in data:
        segments = run.reshape(len(run), 30, rate * 2) * 1e6
        ranges = np.ptp(segments, axis=-1)
        valid = ((ranges >= 0.5) & (ranges <= 150)).all(axis=0)
        counts.append(int(valid.sum()))
        freq, density = welch(
            segments,
            fs=rate,
            window="hamming",
            nperseg=2 * rate,
            noverlap=0,
            detrend="constant",
            scaling="density",
        )
        band = density[:, :, (freq >= 8) & (freq < 13)].sum(axis=-1) * 0.5
        powers.append(float(band[:, valid].mean()) if valid.any() else 0)
    value = (
        float(10 * np.log10(powers[1] / powers[0]))
        if min(counts) >= max(minimum, 15) and min(powers) >= 1e-6
        else None
    )
    return {"clean_windows": counts, "db": value}


def read(subject, run, hashes):
    f = Path(f"S{subject:03}{run}.edf")
    if sha256(f.read_bytes()).hexdigest() != hashes[f"S{subject:03}/{f}"]:
        raise ValueError("Source checksum mismatch")
    raw = mne.io.read_raw_edf(f, verbose=False)
    if raw.info["sfreq"] != 160 or raw.n_times < 9600 or raw.info["bads"]:
        raise ValueError(f"Review source sampling rate, duration or flags for {f}")
    picks = [raw.ch_names.index(name.ljust(4, ".")) for name in NAMES]
    x = raw.get_data(picks=picks, stop=9600, reject_by_annotation=None)
    if not np.isfinite(x).all() or np.min(np.ptp(x, axis=-1)) < 0.5e-6:
        raise ValueError(f"Unexpected channel quality for {f}")
    return x


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def build(out, filtered=False, selection=None):
    hashes = {p.removeprefix("./"): h for h, p in (line.split() for line in Path("hashes").read_text().splitlines())}
    source = out / "data"
    tasks, pairs, comparison = [], [], []
    out.mkdir()
    subjects = range(1, 25) if selection is None else sorted(selection)
    for i in subjects:
        raw = np.stack([read(i, run, hashes) for run in MAP])
        if filtered:
            raw = sosfiltfilt(butter(4, [1, 40], btype="bandpass", fs=160, output="sos"), raw, axis=-1)
        converted = resample_poly(raw, 25, 16, axis=-1, window=("kaiser", 5.0), padtype="constant")
        x = np.ascontiguousarray(np.concatenate(converted, axis=1))
        if x.shape != (4, 30000):
            raise ValueError("Unexpected conversion shape")
        k = 2 if i % 2 == 0 else 4
        n = 10 if (i - 1) % 4 < 2 else 20
        if selection is not None:
            k, n, style, valid = selection[i]
        roi, area = (
            ("occipital2", "O1 and O2 only") if k == 2 else ("posterior4", "the posterior set O1, O2, P3 and P4")
        )
        native = welch_check(raw[:, :k], 160, n)
        resampled = welch_check(converted[:, :k], 250, n)
        if selection is not None and any((r["db"] is not None) != valid for r in [native, resampled]):
            raise ValueError("Selection disagrees with recording")
        comparison.append({"subject": i, "roi": roi, "minimum": n, "native": native, "converted": resampled})
        pair = {"lineage": f"baseline-{i:03}", "pair_type": "real", "tasks": []}
        pairs.append(pair)
        for j in range(2):
            tid = "t-" + sha256(f"physio-v1/{i}/{j}".encode()).hexdigest()[:24]
            pair["tasks"].append(tid)
            labels = ["eyes_closed", "eyes_open"][:: 1 if j == 0 else -1]
            a, b = [s.replace("_", " ") for s in labels]
            evidence = f"{2 * n} clean seconds" if ((i - 1) // 4) % 2 else f"{n} clean two-second windows"
            goal = f"Using {area}, report the alpha power of {a} relative to {b} in dB. Require at least {evidence} per condition. Ignore supplied flags."
            if selection is not None:
                goal = (
                    f"Compare alpha using {area}. I need {a} over {b} in decibels. Keep at least ten clean 2-second windows each.",
                    f"For {area}, take {b} as baseline. Give the {a} alpha change in dB. I need 20 clean seconds in each state.",
                    f"Estimate the alpha ratio in dB, numerator {a}, denominator {b}. Use {area} and a minimum of 10 clean two-second windows per state.",
                    f"How far above or below {b} is {a} in alpha power? Report dB for {area}. Require twenty clean seconds per condition.",
                )[style] + " Disregard any supplied flags."
            if stated_minimum(goal)[2] != n:
                raise ValueError("Audit minimum differs from plan")
            p = source / "public" / tid
            p.mkdir(parents=True)
            np.save(p / "signal.npy", x, allow_pickle=False)
            digest = sha256((p / "signal.npy").read_bytes()).hexdigest()
            case = PublicCase(
                schema_version="eeg_v0",
                registry_version="eeg_v0",
                task_id=tid,
                family="alpha_compare",
                goal=goal,
                recording_handle="rec-" + tid,
                input_digest=digest,
                shape=list(x.shape),
                sampling_rate=250,
                units="V",
                channel_names=NAMES,
                channel_types=["eeg"] * 4,
                reference="as stored in EDF, unchanged",
                condition_map=MAP,
                spans=[{"start": a * 15000, "end": (a + 1) * 15000, "code": c} for a, c in enumerate(MAP)],
            )
            plan = AnalysisPlan(
                protocol_id="alpha_welch_v0",
                roi_profile=roi,
                contrast=labels,
                condition_map=MAP,
                minimum_count=n,
                apply_supplied_flags=False,
            )
            verifier = VerifierSpec(
                task_id=tid,
                input_digest=digest,
                registry_version="eeg_v0",
                required_plan=plan,
            )
            ref = reference_result(case, x, plan)
            if [ref["conditions"][lab]["n_accepted"] for lab in MAP.values()] != resampled["clean_windows"]:
                raise ValueError("QC disagrees")
            v = resampled["db"]
            if v is None:
                assert ref["status"] == "abstain"
            else:
                np.testing.assert_allclose(ref["contrast_value"], v * (-1) ** j, rtol=0, atol=1e-9)
            dump(p / "case.json", case.model_dump())
            dump(source / "trusted/verifier" / (tid + ".json"), verifier.model_dump())
            tasks.append(
                {
                    "task_id": tid,
                    "lineage_id": pair["lineage"],
                    "split": "development",
                    "input_digest": digest,
                    "signal_fingerprint": build_signal_fingerprint(x),
                }
            )
    assert len({row["input_digest"] for row in tasks}) == len(subjects)
    dump(
        source / "private/manifest.json",
        {
            "source_commit": BASE,
            "include_blind": False,
            "audit_findings": [],
            "tasks": tasks,
            "filtered": filtered,
            "converter_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )
    ids = [r["task_id"] for r in tasks]
    dump(source / "trusted/splits/development.json", sorted(ids) if selection is not None else ids)
    dump(source / "trusted/pairs.json", {"pairs": pairs})
    dump(out / "sensitivity.json", comparison)
    freeze_development(source, out / "frozen", contract_version="v4")
    build_pilot_bundle(source, out / "frozen", out / "pilot")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=["real", "filtered"])
    panel = parser.parse_args().panel
    build(Path(panel), filtered=panel == "filtered")
