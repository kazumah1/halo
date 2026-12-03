"""Prepare and verify a portable, allowlisted spectral pilot bundle."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.halo.freeze import EVALUATION_SPLITS, verify_frozen_split
from projects.eeg.halo.smoke_inputs import build_evaluation_config

_CONTAINER_PUBLIC = Path("/pilot/public")


def _require_entries(directory: Path, names: set[str]) -> None:
    if directory.is_symlink() or {entry.name for entry in directory.iterdir()} != names:
        raise ValueError(f"unexpected bundle entries in {directory.name}")
    if any(entry.is_symlink() for entry in directory.iterdir()):
        raise ValueError(f"bundle symlink in {directory.name}")


def verify_pilot_bundle(bundle: Path, expected_freeze: Path, *, split: str = "development") -> dict:
    """Verify transferred bytes against the checkpointed freeze and evaluator contract."""
    if split not in EVALUATION_SPLITS:
        raise ValueError("Only a frozen evaluation split can be verified")
    _require_entries(bundle, {"public", "trusted"})
    public, trusted = bundle / "public", bundle / "trusted"
    dataset_name = f"{split}.jsonl"
    _require_entries(trusted, {dataset_name, "evaluation.yaml", "freeze.json"})
    freeze_bytes = (trusted / "freeze.json").read_bytes()
    if freeze_bytes != expected_freeze.read_bytes():
        raise ValueError("bundle freeze differs from the checkpointed freeze")
    freeze = json.loads(freeze_bytes)
    if freeze["split"] != split:
        raise ValueError("bundle does not contain the requested evaluation split")
    entries = {entry["task_id"]: entry for entry in freeze["inputs"]}
    if not entries or len(entries) != freeze["cases"] or len(entries) != len(freeze["inputs"]):
        raise ValueError("freeze case count differs from its task IDs")
    _require_entries(public, set(entries))
    dataset = (trusted / dataset_name).read_bytes()
    if hashlib.sha256(dataset).hexdigest() != freeze["dataset_sha256"]:
        raise ValueError("bundle evaluator rows differ from the frozen dataset")
    if [json.loads(line)["task_id"] for line in dataset.splitlines()] != list(entries):
        raise ValueError("bundle evaluator rows differ from freeze ordering")
    config_bytes = (trusted / "evaluation.yaml").read_bytes()
    if json.loads(config_bytes) != build_evaluation_config(
        _CONTAINER_PUBLIC, contract_version=freeze.get("contract_version", "v0")
    ):
        raise ValueError("bundle evaluation config differs from the pilot contract")
    for task_id, entry in entries.items():
        case = load_public_case(public, task_id)
        case_path = public / task_id
        _require_entries(case_path, {"case.json", "signal.npy"})
        if hashlib.sha256((case_path / "case.json").read_bytes()).hexdigest() != entry["case_sha256"]:
            raise ValueError(f"bundle metadata differs from frozen input for {task_id}")
        if case.input_digest != entry["signal_sha256"]:
            raise ValueError(f"bundle signal differs from frozen input for {task_id}")
    return {
        "cases": len(entries),
        "dataset_sha256": freeze["dataset_sha256"],
        "freeze_sha256": hashlib.sha256(freeze_bytes).hexdigest(),
        "evaluation_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
    }


def build_pilot_bundle(source: Path, frozen: Path, output: Path, *, split: str = "development") -> dict:
    """Copy only evaluation inputs and bind the public root to the container mount."""
    freeze = verify_frozen_split(source, frozen, split=split)
    output.mkdir(mode=0o700, parents=True)
    trusted = output / "trusted"
    trusted.mkdir(mode=0o700)
    for filename in (f"{split}.jsonl", "freeze.json"):
        shutil.copyfile(frozen / filename, trusted / filename)
    config = build_evaluation_config(_CONTAINER_PUBLIC, contract_version=freeze.get("contract_version", "v0"))
    (trusted / "evaluation.yaml").write_text(json.dumps(config, indent=2) + "\n")
    for entry in freeze["inputs"]:
        task_id = entry["task_id"]
        dest = output / "public" / task_id
        dest.mkdir(mode=0o700, parents=True)
        for filename in ("case.json", "signal.npy"):
            shutil.copyfile(source / "public" / task_id / filename, dest / filename)
    return verify_pilot_bundle(output, frozen / "freeze.json", split=split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--source", required=True, type=Path)
    build.add_argument("--frozen", required=True, type=Path)
    build.add_argument("--output", required=True, type=Path)
    build.add_argument("--split", choices=EVALUATION_SPLITS, default="development")
    verify = commands.add_parser("verify")
    verify.add_argument("--bundle", required=True, type=Path)
    verify.add_argument("--expected-freeze", required=True, type=Path)
    verify.add_argument("--split", choices=EVALUATION_SPLITS, default="development")
    args = parser.parse_args()
    evidence = (
        build_pilot_bundle(args.source, args.frozen, args.output, split=args.split)
        if args.command == "build"
        else verify_pilot_bundle(args.bundle, args.expected_freeze, split=args.split)
    )
    sys.stdout.write(json.dumps(evidence) + "\n")
