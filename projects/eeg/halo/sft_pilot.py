"""Prepare a stock Halo SFT configuration from fingerprinted, audited inputs."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from projects.eeg.halo.sft_preflight import RECIPE, load_training_dataset, training_split_sha256


def prepare_pilot_config(
    dataset: Path,
    preflight_sha256: str,
    run_dir: Path,
    *,
    seed: int,
    steps: int,
    save_every: int,
) -> dict:
    """Reopen the dataset the trainer will load and emit the run configuration and fingerprints."""
    if not 0 < save_every <= steps or seed < 0:
        raise ValueError("Use a nonnegative seed and a checkpoint interval within the step limit")
    if run_dir.exists():
        raise FileExistsError(run_dir)
    dataset = dataset.resolve(strict=True)
    run_dir = run_dir.resolve()
    preflight_bytes = (dataset / "eeg-preflight.json").read_bytes()
    if sha256(preflight_bytes).hexdigest() != preflight_sha256:
        raise ValueError("The mounted preflight report differs from the recorded digest")
    preflight = json.loads(preflight_bytes)
    recipe_bytes = RECIPE.read_bytes()
    if sha256(recipe_bytes).hexdigest() != preflight["recipe_sha256"]:
        raise ValueError("The mounted training recipe differs from the audited recipe")
    recipe = yaml.safe_load(recipe_bytes)
    splits = load_training_dataset(dataset, recipe)
    for split in ("train", "test"):
        audited = preflight["splits"][split]
        if len(splits[split]) != audited["rows"] or training_split_sha256(splits[split]) != audited["content_sha256"]:
            raise ValueError(f"The {split} split differs from the audited training inputs")

    config = recipe | {
        "dataset": [str(dataset)],
        "output_dir": str(run_dir / "checkpoints"),
        "seed": seed,
        "data_seed": seed,
        "max_steps": steps,
        "gradient_accumulation_steps": 4,
        "save_strategy": "steps",
        "save_steps": save_every,
        "eval_strategy": "steps",
        "eval_steps": save_every,
        "logging_steps": 1,
        "push_to_hub": False,
    }
    config_bytes = yaml.safe_dump(config, sort_keys=False).encode()
    inputs = {
        "training_config_sha256": sha256(config_bytes).hexdigest(),
        "preflight_sha256": preflight_sha256,
        "contract_sha256": preflight["contract_sha256"],
        "model_revision": recipe["model_revision"],
        "splits": {split: preflight["splits"][split]["content_sha256"] for split in ("train", "test")},
    }
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run_dir.parent) as scratch:
        staged = Path(scratch) / "pilot"
        staged.mkdir()
        (staged / "training.yaml").write_bytes(config_bytes)
        (staged / "inputs.json").write_text(json.dumps(inputs, indent=2, sort_keys=True) + "\n")
        if run_dir.exists():
            raise FileExistsError(run_dir)
        staged.rename(run_dir)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--preflight-sha256", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--save-every", type=int, required=True)
    args = parser.parse_args()
    prepare_pilot_config(
        args.dataset, args.preflight_sha256, args.run_dir, seed=args.seed, steps=args.steps, save_every=args.save_every
    )
    sys.stdout.write((args.run_dir / "inputs.json").read_text())


if __name__ == "__main__":
    main()
