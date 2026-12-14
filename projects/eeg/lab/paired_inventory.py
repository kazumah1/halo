"""Check private review archives without extracting or running any generated content."""

import argparse
import json
import sys
import tarfile
from hashlib import file_digest
from pathlib import Path

from projects.eeg.lab import ministral_confirm, paired_joint, paired_replay, task


def _audit(bundle, inventory):
    entries = bundle.getmembers()
    if sorted(t.name for t in entries) != sorted(inventory):
        raise ValueError("Archive membership differs")
    for entry in entries:
        if not entry.isfile():
            raise ValueError("Unexpected file type")
        with bundle.extractfile(entry) as stream:
            if file_digest(stream, "sha256").hexdigest() != inventory[entry.name]:
                raise ValueError(f"File content changed for {entry.name}")


def verify_fit(rows, state, receipt, complete, inventory, *, steps=256, seed=42):
    if (
        receipt["step"] != steps
        or receipt["seed"] != seed
        or receipt["model_revision"] != ministral_confirm.model.REVISION
    ):
        raise ValueError("Different training run")
    if complete != {"step": steps, "receipt_sha256": inventory["serving/checkpoint.json"]}:
        raise ValueError("Incomplete training")
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        if inventory["serving/adapter/" + name] != receipt["adapter"][name]:
            raise ValueError(f"Different adapter file {name}")
    for name, key in (
        ("training.yaml", "training_config"),
        ("trainer_state.json", "trainer_state"),
        ("preflight.json", "preflight"),
    ):
        if inventory["state/" + name] != receipt[key + "_sha256"]:
            raise ValueError(f"Different trainer file {name}")
    if state["recipe_sha256"] != receipt["training_config_sha256"]:
        raise ValueError("Recipe differs")
    splits = {"train": [], "test": []}
    for split, _, chat in rows:
        splits[split].append({"messages": task.encode(chat), "tools": "[]"})
    for split, examples in splits.items():
        saved = state["splits"][split]
        if len(examples) != saved["rows"] or task.fingerprint(examples) != saved["messages_sha256"]:
            raise ValueError(f"Trainer messages differ in {split}")
    return {k: len(v) for k, v in splits.items()}


def verify(folder):
    for line in (paired_replay.DOC / "paired.sha256").read_text().splitlines():
        digest, name = line.split()
        with (folder / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Wrong archive {name}")
    inventory = json.loads((folder / "contents.json").read_bytes())
    result = {}
    with tarfile.open(folder / "paired-data.tar.gz") as data, tarfile.open(folder / "paired-models.tar.gz") as models:
        _audit(data, inventory["data"])
        _audit(models, inventory["model"])
        for arm in paired_joint.ARMS:
            with data.extractfile(arm + "/training.jsonl") as stream:
                rows = [json.loads(line) for line in stream]
            files = []
            for name in ("state/preflight.json", "serving/checkpoint.json", "complete.json"):
                with models.extractfile(arm + "/" + name) as stream:
                    files.append(json.load(stream))
            keys = {k.split("/", 1)[1]: v for k, v in inventory["model"].items() if k.startswith(arm + "/")}
            result[arm] = verify_fit(rows, *files, keys)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    sys.stdout.write(task.encode(verify(parser.parse_args().folder)) + "\n")
