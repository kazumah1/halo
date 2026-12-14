"""Verify the unified archives and rescore in the network-disabled Halo image."""

import argparse
import json
import sys
import tarfile
import tempfile
from hashlib import file_digest
from pathlib import Path

from projects.eeg.lab import (
    paired_inventory,
    paired_motor,
    paired_oddball,
    paired_replay,
    paired_transfer,
    task,
    unified_diagnostics,
    unified_fit,
    unified_panel,
)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check_inputs():
    for study in (unified_fit, unified_panel, paired_transfer, paired_oddball):
        if json.loads(study.LOCK.read_bytes()) != study.freeze():
            raise ValueError(f"Unexpected study inputs in {study.__name__}")


def verify_models(path, inventory, rows):
    result = {}
    with tarfile.open(path, "r:gz") as models:
        paired_inventory._audit(models, inventory)
        for seed in unified_fit.SEEDS:
            prefix = f"train{seed}/"
            keys = {k.removeprefix(prefix): v for k, v in inventory.items() if k.startswith(prefix)}

            def read(name, prefix=prefix):
                with models.extractfile(prefix + name) as stream:
                    return json.load(stream)

            if keys["state/training.yaml"] != digest(unified_fit.recipe(seed)):
                raise ValueError("Incorrect training configuration")
            trainer = read("state/trainer_state.json")
            if trainer["global_step"] != 768:
                raise ValueError("Incomplete training")
            result[f"train{seed}"] = paired_inventory.verify_fit(
                rows,
                read("state/preflight.json"),
                read("serving/checkpoint.json"),
                read("complete.json"),
                keys,
                steps=768,
                seed=seed,
            )
    return result


def grade(root, motor=None, erp=None):
    check_inputs()
    result = {"fresh": unified_panel.compare(root / "fresh")}
    if motor:
        table = paired_motor.rows(motor)
    if erp:
        epochs = root / "epochs.json"
        result["conversion"] = paired_oddball.convert(erp, epochs)
    for seed in unified_fit.SEEDS:
        arm = f"train{seed}"
        folder = root / arm
        out = unified_diagnostics.score(folder)
        if motor:
            out["transfer"] = paired_transfer.score(folder, table)
        if erp:
            out["oddball"] = paired_oddball.score(folder / "oddball.jsonl", epochs)
        result[arm] = out
    return result


def replay(folder, motor=None, erp=None, weights=False):
    data = folder / "unified-data.tar.gz"
    models = folder / "unified-models.tar.gz"
    manifest = folder / "contents.json"
    expected = {
        name: sha
        for sha, name in (line.split() for line in (paired_replay.DOC / "unified.sha256").read_text().splitlines())
    }
    for path in (data, manifest, models) if weights else (data, manifest):
        if digest(path) != expected[path.name]:
            raise ValueError(f"Unexpected digest for {path.name}")
    inventory = json.loads(manifest.read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with tarfile.open(data, "r:gz") as bundle:
            paired_inventory._audit(bundle, inventory["data"])
            bundle.extractall(root, filter="data")
        rows = [json.loads(line) for line in (root / "training.jsonl").read_bytes().splitlines()]
        if task.fingerprint(rows) != unified_fit.freeze()["examples"]:
            raise ValueError("Training inputs changed")
        if weights:
            return verify_models(models, inventory["models"], rows)
        return grade(root, motor, erp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--motor", type=Path)
    parser.add_argument("--erp", type=Path)
    parser.add_argument("--weights-only", action="store_true")
    args = parser.parse_args()
    sys.stdout.write(task.encode(replay(args.folder, args.motor, args.erp, args.weights_only)) + "\n")
