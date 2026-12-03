"""Freeze and check a single-GPU Halo LoRA checkpoint before serving or resuming it."""

import argparse
import json
import shutil
import sys
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from safetensors import safe_open

from halo.checkpoint.format import (
    ADAPTER_CONFIG_FILE,
    ADAPTER_SAFETENSORS_FILE,
    OPTIMIZER_STATE_FILES,
    SCHEDULER_STATE_FILE,
    TRAINER_STATE_FILE,
)

_ADAPTER_FILES = (ADAPTER_CONFIG_FILE, ADAPTER_SAFETENSORS_FILE)
_MANIFEST = "checkpoint.json"


def _digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Checkpoint file {path.name} is missing, empty or a symlink")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _validate_lora(path: Path, rank: int, targets: set[str]) -> None:
    with safe_open(path, framework="np") as weights:
        names = weights.keys()
        shapes = {key: weights.get_slice(key).get_shape() for key in names}
    prefixes = {key.removesuffix(".lora_A.weight") for key in shapes if key.endswith(".lora_A.weight")}
    expected = {f"{prefix}.{kind}.weight" for prefix in prefixes for kind in ("lora_A", "lora_B")}
    if not prefixes or shapes.keys() != expected or {name.rsplit(".", 1)[-1] for name in prefixes} != targets:
        raise ValueError("Adapter tensor names do not match the configured LoRA targets")
    for prefix in prefixes:
        left, right = shapes[f"{prefix}.lora_A.weight"], shapes[f"{prefix}.lora_B.weight"]
        if len(left) != 2 or len(right) != 2 or left[0] != rank or right[1] != rank:
            raise ValueError(f"Adapter tensors for {prefix} do not match the configured LoRA rank")


def _inspect_checkpoint(run_dir: Path, step: int) -> tuple[Path, dict]:
    inputs_bytes = (run_dir / "inputs.json").read_bytes()
    inputs = json.loads(inputs_bytes)
    config_bytes = (run_dir / "training.yaml").read_bytes()
    if sha256(config_bytes).hexdigest() != inputs["training_config_sha256"]:
        raise ValueError("Training config does not match the recorded run inputs")
    training = yaml.safe_load(config_bytes)
    if not 0 < step <= training["max_steps"]:
        raise ValueError("Requested checkpoint step is outside the training run")
    checkpoint = run_dir / "checkpoints" / f"checkpoint-{step}"
    if checkpoint.is_symlink() or checkpoint.parent.is_symlink():
        raise ValueError("Checkpoint storage must not use symlinks")
    optimizers = [name for name in OPTIMIZER_STATE_FILES if (checkpoint / name).is_file()]
    resume_names = (TRAINER_STATE_FILE, SCHEDULER_STATE_FILE, "rng_state.pth", *optimizers)
    resume_hashes = {name: _digest(checkpoint / name) for name in resume_names}
    if len(optimizers) != 1:
        raise ValueError("Expected one single-GPU optimizer checkpoint (optimizer.pt or optimizer.bin)")
    if json.loads((checkpoint / TRAINER_STATE_FILE).read_bytes())["global_step"] != step:
        raise ValueError("Trainer state does not match the requested checkpoint step")
    serving_hashes = {name: _digest(checkpoint / name) for name in _ADAPTER_FILES}
    adapter = json.loads((checkpoint / ADAPTER_CONFIG_FILE).read_bytes())
    targets = set(training["lora_target_modules"])
    if (
        adapter["peft_type"] != "LORA"
        or adapter["base_model_name_or_path"] != training["model_name_or_path"]
        or adapter["revision"] != training["model_revision"]
        or adapter["revision"] != inputs["model_revision"]
        or adapter["r"] != training["lora_r"]
        or adapter["lora_alpha"] != training["lora_alpha"]
        or set(adapter["target_modules"]) != targets
    ):
        raise ValueError("Adapter configuration does not match the pinned base and training recipe")
    _validate_lora(checkpoint / ADAPTER_SAFETENSORS_FILE, training["lora_r"], targets)
    return checkpoint, {
        "step": step,
        "seed": training["seed"],
        "base_model": training["model_name_or_path"],
        "model_revision": inputs["model_revision"],
        "training_inputs_sha256": sha256(inputs_bytes).hexdigest(),
        "training_config_sha256": inputs["training_config_sha256"],
        "adapter": serving_hashes,
        "resume_state": resume_hashes,
    }


def freeze_pilot_checkpoint(run_dir: Path, step: int, output: Path) -> dict:
    """Copy only the serving adapter and keep an identity for the private resume state."""
    if output.exists():
        raise FileExistsError(output)
    checkpoint, report = _inspect_checkpoint(run_dir, step)
    payload = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        bundle = Path(scratch) / "bundle"
        adapter = bundle / "adapter"
        adapter.mkdir(parents=True)
        for name in _ADAPTER_FILES:
            shutil.copyfile(checkpoint / name, adapter / name)
        (bundle / _MANIFEST).write_bytes(payload)
        verify_pilot_adapter(bundle, sha256(payload).hexdigest())
        if output.exists():
            raise FileExistsError(output)
        bundle.rename(output)
    return report


def verify_pilot_adapter(bundle: Path, expected_digest: str) -> dict:
    """Reject a copied or modified bundle outside the exact serving allowlist."""
    adapter = bundle / "adapter"
    if (
        bundle.is_symlink()
        or adapter.is_symlink()
        or {path.name for path in bundle.iterdir()} != {"adapter", _MANIFEST}
    ):
        raise ValueError("Serving bundle must contain the adapter and its receipt only")
    if _digest(bundle / _MANIFEST) != expected_digest:
        raise ValueError("Checkpoint receipt differs from its recorded fingerprint")
    report = json.loads((bundle / _MANIFEST).read_bytes())
    if {path.name for path in adapter.iterdir()} != set(_ADAPTER_FILES):
        raise ValueError("Serving adapter contains files outside the allowlist")
    for name in _ADAPTER_FILES:
        if _digest(adapter / name) != report["adapter"][name]:
            raise ValueError(f"Serving file {name} differs from its recorded fingerprint")
    return report


def verify_pilot_resume(run_dir: Path, bundle: Path, expected_digest: str) -> Path:
    report = verify_pilot_adapter(bundle, expected_digest)
    checkpoint, observed = _inspect_checkpoint(run_dir, report["step"])
    if observed != report:
        raise ValueError("Private resume state differs from the recorded checkpoint")
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--run-dir", type=Path, required=True)
    freeze.add_argument("--step", type=int, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--bundle", type=Path, required=True)
    verify.add_argument("--receipt-sha256", required=True)
    verify.add_argument("--resume-run-dir", type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        report = freeze_pilot_checkpoint(args.run_dir, args.step, args.output)
        sys.stdout.write(json.dumps(report | {"receipt_sha256": _digest(args.output / _MANIFEST)}) + "\n")
    elif args.resume_run_dir is not None:
        checkpoint = verify_pilot_resume(args.resume_run_dir, args.bundle, args.receipt_sha256)
        sys.stdout.write(str(checkpoint) + "\n")
    else:
        sys.stdout.write(json.dumps(verify_pilot_adapter(args.bundle, args.receipt_sha256)) + "\n")


if __name__ == "__main__":
    main()
