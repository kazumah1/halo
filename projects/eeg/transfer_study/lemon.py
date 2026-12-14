"""Build fixed, unselected, paired MPI-LEMON requests for the v4 evaluation."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

from projects.eeg.contracts.records import AnalysisPlan, PublicCase, VerifierSpec
from projects.eeg.evaluation.trajectory_audit import stated_minimum
from projects.eeg.generation.cases import build_signal_fingerprint
from projects.eeg.halo.bundle import build_pilot_bundle
from projects.eeg.halo.freeze import freeze_development
from projects.eeg.reference.adapter import reference_result
from projects.eeg.transfer_study import lemon_power, lemon_source
from projects.eeg.transfer_study.lemon_power import LABELS, contrast, convert, site_summary
from projects.eeg.transfer_study.lemon_source import CODES, RATE, SITES, read_minute, sources

EVALUATOR = "19f487b1104ca7b22affea65f8a29b8440d35b70"
REQUESTS = (
    "Set {b} at zero on a dB scale. Where does {a} land for alpha power?",
    "My notes need the change in alpha power in dB when moving from {b} to {a}.",
    "Give the dB ratio of alpha power with {a} above the fraction bar and {b} below it.",
    "Subtract the alpha level in {b} from that in {a}, expressing each level in dB first.",
    "For {a}, measure the signed alpha power difference in dB against a baseline of {b}.",
    "Report a positive alpha contrast in dB if {a} has more power than {b} and a negative one if it has less.",
)


def request(index, reverse):
    style, cell = divmod(index, 4)
    roi, area = ("occipital2", "O1 and O2") if cell % 2 else ("posterior4", "O1, O2, P3 and P4")
    minimum = 20 if cell >= 2 else 10
    amount = f"{minimum} clean two-second windows" if style % 2 else f"{minimum * 2} clean seconds"
    labels = list(LABELS if reverse else reversed(LABELS))
    a, b = [lab.replace("_", " ") for lab in labels]
    goal = REQUESTS[style].format(a=a, b=b)
    goal += f" Limit the analysis to {area}. Each state needs at least {amount}. Ignore any supplied flags."
    plan = AnalysisPlan(
        protocol_id="alpha_welch_v0",
        roi_profile=roi,
        condition_map=dict(zip(CODES, LABELS, strict=True)),
        minimum_count=minimum,
        apply_supplied_flags=False,
        contrast=labels,
    )
    if stated_minimum(goal)[2] != minimum:
        raise ValueError("Audit minimum differs from plan")
    return goal, plan


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _case(data, index, reverse, signal, check):
    task = "t-" + sha256(f"lemon-v1/{index}/{reverse}".encode()).hexdigest()[:24]
    destination = data / "public" / task
    destination.mkdir(parents=True)
    np.save(destination / "signal.npy", signal, allow_pickle=False)
    digest = sha256((destination / "signal.npy").read_bytes()).hexdigest()
    goal, plan = request(index, reverse)
    case = PublicCase(
        schema_version="eeg_v0",
        registry_version="eeg_v0",
        task_id=task,
        family="alpha_compare",
        goal=goal,
        recording_handle="rec-" + task,
        input_digest=digest,
        shape=list(signal.shape),
        sampling_rate=250,
        units="V",
        channel_names=list(SITES),
        channel_types=["eeg"] * 4,
        reference="as recorded, unchanged",
        condition_map=plan.condition_map,
        spans=[{"start": i * 15000, "end": (i + 1) * 15000, "code": code} for i, code in enumerate(CODES)],
    )
    ref = reference_result(case, signal, plan)
    if [ref["conditions"][key]["n_accepted"] for key in LABELS] != check["clean_windows"]:
        raise ValueError("Reference QC disagreement")
    if check["db"] is None:
        if ref["status"] != "abstain":
            raise ValueError("Reference eligibility disagreement")
    else:
        np.testing.assert_allclose(ref["contrast_value"], (-1 if reverse else 1) * check["db"], rtol=0, atol=1e-9)
    verifier = VerifierSpec(task_id=task, input_digest=digest, registry_version="eeg_v0", required_plan=plan)
    _write(destination / "case.json", case.model_dump())
    _write(data / "trusted/verifier" / (task + ".json"), verifier.model_dump())
    return {
        "task_id": task,
        "input_digest": digest,
        "split": "development",
        "lineage_id": f"lemon-{index + 1:03}",
        "signal_fingerprint": build_signal_fingerprint(signal),
    }


def build(cache, output, download=False):
    records = sources(cache, download)
    output.mkdir(mode=0o700, parents=True)
    data = output / "data"
    pairs, tasks, sites, sensitivity = [], [], [], []
    for i, record in enumerate(records):
        subject = record["subject"]
        raw = read_minute(cache / subject, record["starts"])
        native, converted = convert(raw)
        sites.append({"subject": subject, "sites": site_summary(converted)})
        _, plan = request(i, False)
        channels = 2 if plan.roi_profile == "occipital2" else 4
        check = contrast(converted, 250, channels, plan.minimum_count)
        sensitivity.append(
            {
                "subject": subject,
                "roi": plan.roi_profile,
                "minimum": plan.minimum_count,
                "native": contrast(native, RATE, channels, plan.minimum_count),
                "converted": check,
            }
        )
        signal = np.ascontiguousarray(np.concatenate(converted, axis=1))
        rows = [_case(data, i, reverse, signal, check) for reverse in (False, True)]
        tasks.extend(rows)
        pairs.append({"lineage": rows[0]["lineage_id"], "pair_type": "real", "tasks": [r["task_id"] for r in rows]})
    if len({t["input_digest"] for t in tasks}) != len(records):
        raise ValueError("Expected distinct recordings")
    scripts = [Path(script) for script in (__file__, lemon_source.__file__, lemon_power.__file__)]
    _write(
        data / "private/manifest.json",
        {
            "source_commit": EVALUATOR,
            "converter_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in scripts},
            "include_blind": False,
            "audit_findings": [],
            "tasks": tasks,
            "sources": records,
        },
    )
    _write(data / "trusted/splits/development.json", sorted(t["task_id"] for t in tasks))
    _write(data / "trusted/pairs.json", {"pairs": pairs})
    _write(output / "sensitivity.json", sensitivity)
    _write(output / "sites.json", sites)
    freeze_development(data, output / "frozen", minimum_cases=48, contract_version="v4")
    return build_pilot_bundle(data, output / "frozen", output / "pilot")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    sys.stdout.write(json.dumps(build(args.cache, args.output, args.download), indent=2) + "\n")
