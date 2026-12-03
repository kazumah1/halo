"""Freeze an audited collection split for matched offline and served evaluation."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from projects.eeg.contracts.erp_tools import EEG_SYSTEM_PROMPTS, ERP_CONTRACT_VERSION, EEGContractVersion
from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import VerifierSpec
from projects.eeg.halo.smoke_inputs import build_evaluation_config

EVALUATION_SPLITS = ("development", "blind_test")


def _split_tasks(collection: dict, split: str) -> dict[str, dict]:
    if split not in EVALUATION_SPLITS:
        raise ValueError("Only an evaluation split can be frozen")
    sealed = split == "blind_test"
    if collection["include_blind"] is not sealed or collection["audit_findings"]:
        raise ValueError(f"freezing {split} requires an audited {'sealed' if sealed else 'non-blind'} collection")
    allowed = {"train", *EVALUATION_SPLITS} if sealed else {"train", "development"}
    by_task, lineage_splits, digest_splits = {}, {}, {}
    for task in collection["tasks"]:
        task_id = task["task_id"]
        task_split = task["split"]
        if task_id in by_task or task_split not in allowed:
            raise ValueError("collection has a duplicate task or an unexpected split")
        by_task[task_id] = task
        for key, assignments in (("lineage_id", lineage_splits), ("input_digest", digest_splits)):
            if assignments.setdefault(task[key], task_split) != task_split:
                raise ValueError(f"collection repeats {key} across splits")
    return {task_id: task for task_id, task in by_task.items() if task["split"] == split}


def freeze_collection_split(
    source: Path, output: Path, *, split: str, minimum_cases: int = 40, contract_version: EEGContractVersion = "v0"
) -> dict:
    """Write a trusted evaluator dataset and fingerprints from an audited collection."""
    if minimum_cases < 1:
        raise ValueError("minimum_cases must be positive")
    if output.exists():
        raise FileExistsError(output)
    source = source.resolve(strict=True)
    manifest_bytes = (source / "private" / "manifest.json").read_bytes()
    collection = json.loads(manifest_bytes)
    commit = collection.get("source_commit")
    if not isinstance(commit, str) or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ValueError("collection must record a full source commit")
    expected = _split_tasks(collection, split)
    if split == "development":
        split_ids = json.loads((source / "trusted/splits/development.json").read_bytes())
        if set(split_ids) != expected.keys() or len(split_ids) != len(expected):
            raise ValueError("development split index differs from collection manifest")
    if len(expected) < minimum_cases:
        raise ValueError(f"{split} split has {len(expected)} cases, below minimum {minimum_cases}")

    rows, fingerprints = [], []
    public = source / "public"
    family = "erp_mean_contrast" if contract_version == ERP_CONTRACT_VERSION else "alpha_compare"
    for task_id in sorted(expected):
        case = load_public_case(public, task_id)
        if case.family != family:
            raise ValueError(f"contract {contract_version} cannot evaluate the {case.family} case {task_id}")
        raw_verifier = (source / "trusted" / "verifier" / f"{task_id}.json").read_bytes()
        verifier = VerifierSpec.model_validate_json(raw_verifier)
        if (verifier.task_id, verifier.input_digest, verifier.registry_version) != (
            case.task_id,
            case.input_digest,
            case.registry_version,
        ) or case.input_digest != expected[task_id]["input_digest"]:
            raise ValueError(f"case, verifier, and collection disagree for {task_id}")
        rows.append({"prompt": case.goal, "task_id": task_id, "verifier_spec": verifier.model_dump_json()})
        fingerprints.append(
            {
                "task_id": task_id,
                "case_sha256": hashlib.sha256((public / task_id / "case.json").read_bytes()).hexdigest(),
                "signal_sha256": case.input_digest,
                "verifier_sha256": hashlib.sha256(raw_verifier).hexdigest(),
            }
        )

    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    config = (json.dumps(build_evaluation_config(public, contract_version=contract_version), indent=2) + "\n").encode()
    freeze = {
        "split": split,
        "cases": len(rows),
        "lineages": len({task["lineage_id"] for task in expected.values()}),
        "collection_source_commit": commit,
        "collection_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "dataset_sha256": hashlib.sha256(payload).hexdigest(),
        "evaluation_config_sha256": hashlib.sha256(config).hexdigest(),
        "inputs": fingerprints,
    }
    if contract_version != "v0":
        freeze["contract_version"] = contract_version
    output.mkdir(mode=0o700, parents=True)
    (output / f"{split}.jsonl").write_bytes(payload)
    (output / "evaluation.yaml").write_bytes(config)
    (output / "freeze.json").write_text(json.dumps(freeze, indent=2) + "\n")
    return freeze


def freeze_development(
    source: Path, output: Path, *, minimum_cases: int = 40, contract_version: EEGContractVersion = "v0"
) -> dict:
    return freeze_collection_split(
        source, output, split="development", minimum_cases=minimum_cases, contract_version=contract_version
    )


def verify_frozen_split(source: Path, output: Path, *, split: str) -> dict:
    """Reject any change to the frozen evaluation inputs or contract."""
    freeze = json.loads((output / "freeze.json").read_bytes())
    if split not in EVALUATION_SPLITS or freeze["split"] != split:
        raise ValueError("freeze does not contain the requested evaluation split")
    dataset = (output / f"{split}.jsonl").read_bytes()
    config_bytes = (output / "evaluation.yaml").read_bytes()
    manifest = (source / "private/manifest.json").read_bytes()
    for payload, filename, key in (
        (dataset, f"{split}.jsonl", "dataset_sha256"),
        (config_bytes, "evaluation.yaml", "evaluation_config_sha256"),
        (manifest, "manifest.json", "collection_sha256"),
    ):
        if hashlib.sha256(payload).hexdigest() != freeze[key]:
            raise ValueError(f"frozen fingerprint mismatch for {filename}")
    rows = [json.loads(line) for line in dataset.splitlines()]
    tasks = _split_tasks(json.loads(manifest), split)
    expected = sorted(tasks)
    if (
        not expected
        or freeze["cases"] != len(expected)
        or [entry["task_id"] for entry in freeze["inputs"]] != expected
        or [row["task_id"] for row in rows] != expected
    ):
        raise ValueError("frozen case ordering or membership differs from the audited split")
    public = source.resolve(strict=True) / "public"
    config = json.loads(config_bytes)
    if config["environment_kwargs"]["public_root"] != str(public):
        raise ValueError("evaluation config public_root differs from the frozen source")
    if config != build_evaluation_config(public, contract_version=freeze.get("contract_version", "v0")):
        raise ValueError("evaluation config differs from the frozen EEG contract")
    for entry, row in zip(freeze["inputs"], rows, strict=True):
        task_id = entry["task_id"]
        case = load_public_case(public, task_id)
        metadata = public / task_id / "case.json"
        if hashlib.sha256(metadata.read_bytes()).hexdigest() != entry["case_sha256"]:
            raise ValueError(f"frozen public manifest mismatch for {task_id}")
        verifier = source / "trusted" / "verifier" / f"{task_id}.json"
        verifier_bytes = verifier.read_bytes()
        if hashlib.sha256(verifier_bytes).hexdigest() != entry["verifier_sha256"]:
            raise ValueError(f"frozen verifier mismatch for {task_id}")
        if case.input_digest != entry["signal_sha256"] or case.input_digest != tasks[task_id]["input_digest"]:
            raise ValueError(f"frozen signal mismatch for {task_id}")
        if row != {
            "task_id": task_id,
            "prompt": case.goal,
            "verifier_spec": VerifierSpec.model_validate_json(verifier_bytes).model_dump_json(),
        }:
            raise ValueError(f"frozen evaluator row differs from its audited case for {task_id}")
    return freeze


def verify_frozen_development(source: Path, output: Path) -> dict:
    return verify_frozen_split(source, output, split="development")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--minimum-cases", default=40, type=int)
    parser.add_argument("--split", choices=EVALUATION_SPLITS, default="development")
    parser.add_argument("--contract-version", choices=tuple(EEG_SYSTEM_PROMPTS))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        manifest = verify_frozen_split(args.source, args.output, split=args.split)
        if args.contract_version is not None and args.contract_version != manifest.get("contract_version", "v0"):
            parser.error("--contract-version differs from the existing freeze")
    else:
        manifest = freeze_collection_split(
            args.source,
            args.output,
            split=args.split,
            minimum_cases=args.minimum_cases,
            contract_version=args.contract_version or "v0",
        )
    sys.stdout.write(json.dumps({key: manifest[key] for key in ("cases", "lineages", "dataset_sha256")}) + "\n")
