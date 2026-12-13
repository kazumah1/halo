"""Verify the three local EEG release trees offline, before uploading any files."""

import argparse
import json
import sys
from hashlib import file_digest, sha256
from pathlib import Path

from projects.eeg.halo.bundle import verify_pilot_bundle
from projects.eeg.halo.release_eval import EVIDENCE, PROTOCOL_SHA256
from projects.eeg.halo.sealed_isolation import read_comparison_protocol, read_isolation_receipt

# SHA-256 of the audited 26-file model and training inventory, excluding editable root cards.
PAYLOAD_SHA256 = "4f3addb26696f33d04c8d897e4f53a6dc7fc1731d526f8b5ffe62d8fd9fbc86b"


def regular_files(directory: Path) -> list[Path]:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Expected a real release directory")
    files = []
    for entry in directory.iterdir():
        if entry.is_symlink():
            raise ValueError("Release trees must not contain symlinks")
        if entry.is_dir():
            files.extend(regular_files(entry))
        elif entry.is_file():
            files.append(entry)
        else:
            raise ValueError("Unexpected device or special file")
    if not files:
        raise ValueError("Empty directory in release tree")
    return files


def fingerprint(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_payload(model: Path, training: Path) -> int:
    inventory = {}
    for group, root in (("model", model), ("data", training)):
        for path in regular_files(root):
            if path != root / "README.md":
                key = f"{group}/{path.relative_to(root).as_posix()}"
                inventory[key] = {"bytes": path.stat().st_size, "sha256": fingerprint(path)}
    if sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest() != PAYLOAD_SHA256:
        raise ValueError("Model or training tree has extra, missing or modified payload files")
    return len(inventory)


def card_review(root: Path) -> dict:
    card = root / "README.md"
    if not card.is_file() or not card.stat().st_size:
        raise ValueError("Missing or empty README.md")
    text = card.read_text().lower()
    return {
        "sha256": fingerprint(card),
        "mentions_competition": "white circle halo competition" in text,
        "draft_or_pending_text": "draft" in text or "pending" in text,
        "writeup_link_present": "https://huggingface.co/spaces/" in text or ".lovable.app" in text,
    }


def verify_inventory(model: Path, training: Path, cohort: Path, *, standalone: bool) -> dict:
    count = verify_payload(model, training)
    cards = {"model": card_review(model), "training": card_review(training)}
    isolation_root = EVIDENCE if standalone else cohort.parent
    if not standalone:
        if isolation_root.is_symlink() or {p.name for p in isolation_root.iterdir()} != {
            "README.md",
            "isolation.json",
            "cohort",
        }:
            raise ValueError("Evaluation root must contain only the card, isolation receipt and cohort")
        if any(p.is_symlink() for p in isolation_root.iterdir()):
            raise ValueError("Evaluation root must not contain symlinks")
        if not (isolation_root / "isolation.json").is_file():
            raise ValueError("Expected a regular isolation receipt")
        cards["evaluation"] = card_review(isolation_root)

    plan = read_comparison_protocol(EVIDENCE / "replay-protocol.json", PROTOCOL_SHA256)
    locked = plan["sealed_isolation"]
    files = regular_files(cohort)
    freeze = cohort / "trusted/freeze.json"
    if fingerprint(freeze) != plan["cohort_freeze_sha256"]:
        raise ValueError("Evaluation freeze differs from the locked protocol")
    identity = verify_pilot_bundle(cohort, freeze, split=plan["split"])
    if identity != json.loads((EVIDENCE / "sealed-aggregate.json").read_bytes())["cohort"]:
        raise ValueError("Portable evaluation files differ from the recorded run")
    isolation = read_isolation_receipt(isolation_root / locked["path"], locked["sha256"], identity)
    preflight = training / "dataset/eeg-preflight.json"
    if (
        fingerprint(preflight) != isolation["sft_preflight_sha256"]
        or fingerprint(training / "export/manifest.json") != isolation["export_manifest_sha256"]
    ):
        raise ValueError("Training export differs from the isolation receipt")
    for rep in plan["repetitions"]:
        if fingerprint(model / rep["bundle"] / "checkpoint.json") != rep["receipt_sha256"]:
            raise ValueError("Adapter receipt differs from the locked protocol")
    return {
        "payload_files": count,
        "adapter_seeds": [rep["training_seed"] for rep in plan["repetitions"]],
        "training_split_rows": {k: v["rows"] for k, v in json.loads(preflight.read_bytes())["splits"].items()},
        "evaluation_files_in_cohort": len(files),
        "evaluation_cases": identity["cases"],
        "evaluation_root_checked": not standalone,
        "cards_for_manual_review": cards,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluation", type=Path, help="Evaluation root with README.md, isolation.json and cohort/")
    mode.add_argument("--cohort", type=Path, help="Check a separate portable cohort before packaging")
    args = parser.parse_args()
    try:
        report = verify_inventory(
            args.model, args.training, args.cohort or args.evaluation / "cohort", standalone=args.cohort is not None
        )
    except (ValueError, OSError, KeyError, TypeError):
        sys.exit("Release inventory failed. Check the file roster, cards, locked hashes and cohort format.")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
