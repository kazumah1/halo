"""Verify independent training receipts and score their paired prediction archives."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import yaml

from projects.eeg.halo.node_score import verify_inputs
from projects.eeg.transfer_study import report
from projects.eeg.transfer_study.judge import STUDY


def check_training(folder: Path, seed: int) -> str:
    receipt = folder / "serving/checkpoint.json"
    record = json.loads(receipt.read_bytes())
    if seed not in (43, 44) or record["seed"] != seed or record["step"] != 64:
        raise ValueError("Wrong training replicate")
    config = (folder / "training.yaml").read_bytes()
    settings = yaml.safe_load((STUDY / "training.yaml").read_bytes())
    if yaml.safe_load(config) != settings | {"seed": seed, "data_seed": seed}:
        raise ValueError("Training changed beyond the seed")
    expected = json.loads((STUDY / "inputs.json").read_bytes())
    inputs = (folder / "inputs.json").read_bytes()
    config_hash = sha256(config).hexdigest()
    if json.loads(inputs) != expected | {"training_config_sha256": config_hash}:
        raise ValueError("Training inputs changed")
    if (
        record["training_config_sha256"] != config_hash
        or record["training_inputs_sha256"] != sha256(inputs).hexdigest()
    ):
        raise ValueError("Training receipt mismatch")
    return sha256(receipt.read_bytes()).hexdigest()


def assess(kit: Path, folder: Path, seed: int) -> dict:
    digest = check_training(folder, seed)
    root = kit / "cohorts/synthetic"
    verify_inputs(root / "pilot", root / "frozen/freeze.json", folder / "serving", digest)
    result = report.assess(root, folder / "archives", replica_receipt=digest, controls=kit / "archives/synthetic")
    main = json.loads((STUDY / "results/synthetic.json").read_bytes())
    if result["identity"] != main["identity"]:
        raise ValueError("Different evaluation panel")
    for control in ("base_checklist", "original_checklist"):
        if result["results"][control] != main["results"][control]:
            raise ValueError("Control evidence changed")
    return {"seed": seed, "receipt_sha256": digest, **result}


if __name__ == "__main__":
    kit, seed, path = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    result = assess(kit, kit / f"replicas/{seed}", seed)
    with path.open("x") as out:
        json.dump(result, out, indent=2, sort_keys=True)
