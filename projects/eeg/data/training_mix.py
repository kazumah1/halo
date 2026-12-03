"""Select the spectral training mix and prove its coverage and isolation.

``build`` selects every train-split task whose goal family is in the
collection's train families (no subsampling) and records, per task, the literal
minimum stated in the goal, the reference outcome and request class, whether
the minimum is outcome-decisive, and the coverage axes. Isolation checks run
against other collections' non-train tasks and frozen datasets and fail loudly.
``verify`` recomputes the whole file and requires a byte-identical match.
"""

import argparse
import json
import math
import re
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import VerifierSpec
from projects.eeg.generation.cases import build_signal_fingerprint
from projects.eeg.reference.adapter import reference_result

_NUMBER_WORDS = {"ten": 10, "twenty": 20}

_HELD_OUT_MARKERS = re.compile(
    r"\bover\b|\bminus\b|\bexceed|compare with|\bO1\b|\bO2\b|\bP3\b|\bP4\b|\bfour\b|\btwo\b|\bpair\b|quartet"
    r"|closed-eyes|open-eyes|window|mark as bad|unreliable",
    re.IGNORECASE,
)

_QC_REASONS = {"insufficient_metadata", "insufficient_roi_channels"}
_MEASURED_REASONS = {"insufficient_clean_windows", "unresolvable_band_power"}


def parse_minimum_literal(goal: str) -> dict:
    """Return the {"amount", "unit"} minimum stated in the goal.

    Covers every minimum wording the spectral generator emits: numeral seconds
    clauses, numeral and word windows clauses, and the protocol default.
    """
    m = re.search(r"(\d+)\s+clean\s+windows\b", goal)
    if m:
        return {"amount": int(m.group(1)), "unit": "windows"}
    m = re.search(r"\b(ten|twenty)\s+clean\s+2-second\s+windows\b", goal)
    if m:
        return {"amount": _NUMBER_WORDS[m.group(1)], "unit": "windows"}
    m = re.search(r"(\d+)\s+clean\s+2-s\s+win", goal)
    if m:
        return {"amount": int(m.group(1)), "unit": "windows"}
    for pattern in (
        r"(\d+)\s+clean\s+seconds\b",
        r"at least (\d+) ?s\b",
        r">=\s*(\d+)\s*s\b",
        r"(\d+)\s+seconds or more\b",
        r"(\d+)\s+s\s+minimum\b",
        r"(\d+)\s+s\s+min\b",
    ):
        m = re.search(pattern, goal)
        if m:
            return {"amount": int(m.group(1)), "unit": "seconds"}
    if re.search(r"default", goal, re.IGNORECASE):
        return {"amount": 10, "unit": "windows"}
    raise ValueError(f"unrecognized minimum clause in goal: {goal!r}")


def _request_class(status: str, reason: str | None) -> str:
    if status == "ok":
        return "answerable"
    if reason in _QC_REASONS:
        return "qc_abstention"
    if reason in _MEASURED_REASONS:
        return "measured_abstention"
    raise ValueError(f"unclassified reference outcome {status}/{reason}")


def _direction(result: dict, contrast: list[str]) -> str | None:
    if result["status"] != "ok" or not result.get("condition_values"):
        return None
    first, second = contrast
    value = 10.0 * math.log10(result["condition_values"][first] / result["condition_values"][second])
    if value > 0.1:
        return "first_higher"
    if value < -0.1:
        return "second_higher"
    return "within_resolution"


def _canonical(data) -> bytes:
    return (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()


def _task_record(collection_root: Path, row: dict) -> dict:
    public_root = Path(collection_root) / "public"
    task_id = row["task_id"]
    case = load_public_case(public_root, task_id)
    signal = np.load(public_root / task_id / "signal.npy")
    verifier = VerifierSpec.model_validate_json(
        (Path(collection_root) / "trusted" / "verifier" / f"{task_id}.json").read_text()
    )
    plan = verifier.required_plan
    result = reference_result(case, signal, plan)
    status, reason = result["status"], result["reason"]
    swapped = plan.model_copy(update={"minimum_count": 20 if plan.minimum_count == 10 else 10})
    alt = reference_result(case, signal, swapped)
    decisive = (alt["status"], alt["reason"]) != (status, reason)
    provenance = json.loads((Path(collection_root) / "private" / "provenance" / f"{task_id}.json").read_text())
    parameters = provenance["case_spec"]["parameters"]
    has_flags = bool(case.bad_channels or case.bad_spans)
    flags = ("apply" if plan.apply_supplied_flags else "ignore") if has_flags else "none"
    return {
        "task_id": task_id,
        "lineage_id": row["lineage_id"],
        "variant": row["variant"],
        "goal_family": row["goal_family"],
        "count_boundary": row.get("split_reason") == "count_boundary",
        "seed": int(row["seed"]),
        "input_digest": case.input_digest,
        "signal_fingerprint": build_signal_fingerprint(signal),
        "goal": case.goal,
        "minimum": parse_minimum_literal(case.goal),
        "expected_outcome": {"status": status, "reason": reason},
        "request_class": _request_class(status, reason),
        "minimum_decisive": decisive,
        "roi_profile": plan.roi_profile,
        "contrast": list(plan.contrast),
        "flags": flags,
        "relabel": bool(row["relabel"]),
        "distractor": bool(parameters.get("distractor")),
        "direction": _direction(result, list(plan.contrast)),
    }


def _sft_validation_lineages(tasks: list[dict], fraction: float, seed: int) -> set[str]:
    """Pick validation lineages: stratify cb vs standard, deterministic order."""
    validation: set[str] = set()
    for cb in (True, False):
        lineage_ids = sorted({t["lineage_id"] for t in tasks if t["count_boundary"] == cb})
        if not lineage_ids:
            continue
        ordered = sorted(lineage_ids, key=lambda lid: sha256(f"{seed}:{lid}".encode()).hexdigest())
        n = max(1, round(fraction * len(ordered)))
        validation.update(ordered[:n])
    return validation


def _coverage(tasks: list[dict]) -> dict:
    def count(key, rows=None):
        return dict(Counter(str(t[key]) for t in (tasks if rows is None else rows)))

    ok = [t for t in tasks if t["request_class"] == "answerable"]
    return {
        "train_tasks": len(tasks),
        "train_lineages": len({t["lineage_id"] for t in tasks}),
        "request_class": count("request_class"),
        "reason": dict(Counter(str(t["expected_outcome"]["reason"]) for t in tasks)),
        "minimum_literal": dict(Counter(f"{t['minimum']['amount']}_{t['minimum']['unit']}" for t in tasks)),
        "minimum_decisive": count("minimum_decisive"),
        "direction": count("direction", ok),
        "order": dict(Counter("/".join(t["contrast"]) for t in tasks)),
        "roi_profile": count("roi_profile"),
        "flags": count("flags"),
        "relabel": count("relabel"),
        "distractor": count("distractor"),
        "count_boundary": count("count_boundary"),
        "variant": count("variant"),
        "goal_family": count("goal_family"),
        "sft_split": count("sft_split"),
    }


def _sft_split_coverage(tasks: list[dict]) -> dict:
    """Per-sft_split counts for the validation-sensitive axes."""
    out = {}
    for split in ("sft_train", "sft_validation"):
        rows = [t for t in tasks if t["sft_split"] == split]
        out[split] = {
            "tasks": len(rows),
            "lineages": len({t["lineage_id"] for t in rows}),
            "request_class": dict(Counter(t["request_class"] for t in rows)),
            "reason": dict(Counter(str(t["expected_outcome"]["reason"]) for t in rows)),
            "minimum_literal": dict(Counter(f"{t['minimum']['amount']}_{t['minimum']['unit']}" for t in rows)),
            "direction": dict(Counter(str(t["direction"]) for t in rows)),
            "count_boundary": dict(Counter(str(t["count_boundary"]) for t in rows)),
        }
    return out


def _non_train_sets(collection_root: Path) -> dict:
    root = Path(collection_root)
    manifest = json.loads((root / "private" / "manifest.json").read_text())
    non_train = [t for t in manifest["tasks"] if t["split"] != "train"]
    fingerprints = set()
    for row in non_train:
        signal = np.load(root / "public" / row["task_id"] / "signal.npy")
        fingerprints.add(build_signal_fingerprint(signal))
    return {
        "task_ids": {t["task_id"] for t in non_train},
        "input_digests": {t["input_digest"] for t in non_train},
        "seeds": {int(t["seed"]) for t in non_train},
        "lineage_ids": {t["lineage_id"] for t in non_train},
        "signal_fingerprints": fingerprints,
    }


def _check_against_collection(tasks: list[dict], other_root: Path) -> dict:
    other = _non_train_sets(other_root)
    checks = {
        "shared_task_id": sorted({t["task_id"] for t in tasks} & other["task_ids"]),
        "shared_input_digest": sorted({t["input_digest"] for t in tasks} & other["input_digests"]),
        "shared_seed": sorted({t["seed"] for t in tasks} & other["seeds"]),
        "shared_signal_fingerprint": sorted({t["signal_fingerprint"] for t in tasks} & other["signal_fingerprints"]),
        "non_train_lineage": sorted({t["lineage_id"] for t in tasks} & other["lineage_ids"]),
    }
    bad = {name: found for name, found in checks.items() if found}
    if bad:
        raise ValueError(f"training mix overlaps {other_root}: {bad}")
    return {"collection": str(other_root), "checks": checks}


def _check_against_freeze(tasks: list[dict], freeze_path: Path) -> dict:
    freeze = json.loads(Path(freeze_path).read_text())
    frozen_ids = {entry["task_id"] for entry in freeze["inputs"]}
    frozen_signals = {entry["signal_sha256"] for entry in freeze["inputs"]}
    checks = {
        "shared_task_id": sorted({t["task_id"] for t in tasks} & frozen_ids),
        "shared_signal_sha256": sorted({t["input_digest"] for t in tasks} & frozen_signals),
    }
    bad = {name: found for name, found in checks.items() if found}
    if bad:
        raise ValueError(f"training mix overlaps {freeze_path}: {bad}")
    return {"freeze": str(freeze_path), "checks": checks}


def build_mix(
    collection_root: Path,
    output: Path | None,
    against_collections: list[Path] | None = None,
    against_freezes: list[Path] | None = None,
    sft_validation_fraction: float = 0.1,
    sft_split_seed: int = 20261203,
) -> dict:
    """Select train tasks, compute coverage, and enforce isolation."""
    collection_root = Path(collection_root)
    manifest = json.loads((collection_root / "private" / "manifest.json").read_text())
    train_families = list(manifest["goal_families"]["train"])
    selected = [
        row for row in manifest["tasks"] if row["split"] == "train" and row["goal_family"] in set(train_families)
    ]
    tasks = [_task_record(collection_root, row) for row in selected]
    validation = _sft_validation_lineages(tasks, sft_validation_fraction, sft_split_seed)
    for task in tasks:
        task["sft_split"] = "sft_validation" if task["lineage_id"] in validation else "sft_train"
    violations = [t["task_id"] for t in tasks if _HELD_OUT_MARKERS.search(t["goal"])]
    if violations:
        raise ValueError(f"held-out marker or window wording in mix goals: {violations}")
    isolation = {
        "against_collections": [
            _check_against_collection(tasks, Path(other)) for other in (against_collections or [])
        ],
        "against_freezes": [_check_against_freeze(tasks, Path(freeze)) for freeze in (against_freezes or [])],
    }
    mix = {
        "collection": str(collection_root),
        "collection_manifest_sha256": sha256((collection_root / "private" / "manifest.json").read_bytes()).hexdigest(),
        "config_sha256": manifest["config_sha256"],
        "generator_version": manifest["generator_version"],
        "source_commit": manifest["source_commit"],
        "selection": {
            "rule": "every train-split task whose goal family is in the manifest train families",
            "train_families": train_families,
        },
        "sft_split": {
            "validation_fraction": sft_validation_fraction,
            "split_seed": sft_split_seed,
            "validation_lineages": sorted(validation),
        },
        "against_collections": [str(Path(p)) for p in (against_collections or [])],
        "against_freezes": [str(Path(p)) for p in (against_freezes or [])],
        "tasks": tasks,
        "coverage": _coverage(tasks),
        "sft_split_coverage": _sft_split_coverage(tasks),
        "isolation": isolation,
    }
    mix["mix_sha256"] = sha256(_canonical(mix)).hexdigest()
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(_canonical(mix))
    return mix


def verify_mix(collection_root: Path, mix_path: Path) -> dict:
    """Rebuild the mix from the collection and require byte-identical content."""
    stored = json.loads(Path(mix_path).read_text())
    sft = stored.get("sft_split") or {}
    rebuilt = build_mix(
        collection_root,
        None,
        [Path(p) for p in stored["against_collections"]],
        [Path(p) for p in stored["against_freezes"]],
        sft_validation_fraction=sft.get("validation_fraction", 0.1),
        sft_split_seed=sft.get("split_seed", 20261203),
    )
    if _canonical(rebuilt) != Path(mix_path).read_bytes():
        raise ValueError("mix does not reproduce: verify failed")
    return rebuilt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--collection", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--against-collection", type=Path, action="append", default=[])
    build.add_argument("--against-freeze", type=Path, action="append", default=[])
    build.add_argument("--sft-validation-fraction", type=float, default=0.1)
    build.add_argument("--sft-split-seed", type=int, default=20261203)
    verify = sub.add_parser("verify")
    verify.add_argument("--collection", type=Path, required=True)
    verify.add_argument("--mix", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "build":
        mix = build_mix(
            args.collection,
            args.output,
            args.against_collection,
            args.against_freeze,
            args.sft_validation_fraction,
            args.sft_split_seed,
        )
        sys.stdout.write(
            json.dumps({"train_tasks": mix["coverage"]["train_tasks"], "mix_sha256": mix["mix_sha256"]}) + "\n"
        )
    else:
        mix = verify_mix(args.collection, args.mix)
        sys.stdout.write(json.dumps({"verified": True, "train_tasks": len(mix["tasks"])}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
