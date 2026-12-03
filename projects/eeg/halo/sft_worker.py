"""Run stock Halo SFT and retain verifiable single-GPU recovery checkpoints."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from halo.checkpoint.format import OPTIMIZER_STATE_FILES, SCHEDULER_STATE_FILE, TRAINER_STATE_FILE
from projects.eeg.halo.sft_checkpoint import freeze_pilot_checkpoint, verify_pilot_adapter, verify_pilot_resume
from projects.eeg.halo.sft_pilot import prepare_pilot_config


def _digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular checkpoint file at {path.name}")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _copy_checked(source: Path, target: Path, digest: str) -> None:
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"Expected a regular checkpoint file at {source.name}")
    with source.open("rb") as original, target.open("xb") as copy:
        shutil.copyfileobj(original, copy)
    if _digest(target) != digest:
        raise ValueError(f"Checkpoint transfer changed {source.name}")


def publish_recovery(run: Path, step: int, snapshot: Path) -> str:
    """Copy the checkpoint to a durable mount and mark it complete after verification."""
    with TemporaryDirectory(dir=run.parent) as staging:
        serving = Path(staging) / "serving"
        receipt = freeze_pilot_checkpoint(run, step, serving)
        digest = _digest(serving / "checkpoint.json")
        snapshot.mkdir(mode=0o700)
        state = snapshot / "state"
        state.mkdir(mode=0o700)
        checkpoint = run / "checkpoints" / f"checkpoint-{step}"
        for name, expected in receipt["resume_state"].items():
            _copy_checked(checkpoint / name, state / name, expected)
        _copy_checked(run / "inputs.json", state / "inputs.json", receipt["training_inputs_sha256"])
        _copy_checked(run / "training.yaml", state / "training.yaml", receipt["training_config_sha256"])
        target_serving = snapshot / "serving"
        (target_serving / "adapter").mkdir(parents=True, mode=0o700)
        for name, expected in receipt["adapter"].items():
            _copy_checked(serving / "adapter" / name, target_serving / "adapter" / name, expected)
        _copy_checked(serving / "checkpoint.json", target_serving / "checkpoint.json", digest)
        verify_pilot_adapter(target_serving, digest)
        with (snapshot / "complete.json").open("x") as marker:
            json.dump({"step": step, "receipt_sha256": digest}, marker)
            marker.write("\n")
    return digest


def restore_recovery(run: Path, snapshot: Path, expected_digest: str) -> Path:
    """Restore one recorded snapshot into a freshly prepared run without replacing existing checkpoints."""
    if snapshot.is_symlink() or {p.name for p in snapshot.iterdir()} != {"serving", "state", "complete.json"}:
        raise ValueError("Recovery snapshot is incomplete")
    marker = snapshot / "complete.json"
    _digest(marker)
    stamp = json.loads(marker.read_bytes())
    if stamp["receipt_sha256"] != expected_digest:
        raise ValueError("Recovery marker differs from the recorded receipt")
    serving = snapshot / "serving"
    receipt = verify_pilot_adapter(serving, expected_digest)
    if stamp["step"] != receipt["step"]:
        raise ValueError("Recovery marker differs from the checkpoint step")
    state = snapshot / "state"
    state_files = receipt["resume_state"]
    core = {TRAINER_STATE_FILE, SCHEDULER_STATE_FILE, "rng_state.pth"}
    if not any(state_files.keys() == core | {name} for name in OPTIMIZER_STATE_FILES):
        raise ValueError("Recovery files differ from the single-GPU checkpoint format")
    if state.is_symlink() or {p.name for p in state.iterdir()} != state_files.keys() | {
        "training.yaml",
        "inputs.json",
    }:
        raise ValueError("Recovery state files differ from their allowlist")
    for file, key in (("training.yaml", "training_config_sha256"), ("inputs.json", "training_inputs_sha256")):
        if _digest(run / file) != receipt[key] or _digest(state / file) != receipt[key]:
            raise ValueError("Recovery requires the same audited data, configuration and mount paths")

    checkpoints = run / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    name = f"checkpoint-{receipt['step']}"
    destination = checkpoints / name
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=run.parent) as scratch:
        staged = Path(scratch)
        restored = staged / "checkpoints" / name
        restored.mkdir(parents=True)
        for file in ("training.yaml", "inputs.json"):
            shutil.copyfile(run / file, staged / file)
        for file, expected in state_files.items():
            _copy_checked(state / file, restored / file, expected)
        for file, expected in receipt["adapter"].items():
            _copy_checked(serving / "adapter" / file, restored / file, expected)
        verify_pilot_resume(staged, serving, expected_digest)
        restored.rename(destination)
    return destination


def train_and_publish(
    command: list[str], run: Path, durable: Path, final_step: int, *, previous_step: int = 0
) -> None:
    """Mirror the latest committed save while Halo trains and require the final step on success."""
    newest = previous_step
    with subprocess.Popen(command) as training:
        try:
            while True:
                exit_code = training.poll()
                checkpoints = (run / "checkpoints").glob("checkpoint-*")
                steps = [
                    int(path.name.removeprefix("checkpoint-"))
                    for path in checkpoints
                    if path.name.removeprefix("checkpoint-").isdigit() and (path / TRAINER_STATE_FILE).is_file()
                ]
                if steps and max(steps) > newest:
                    step = max(steps)
                    digest = publish_recovery(run, step, durable / f"step-{step}")
                    newest = step
                    sys.stdout.write(json.dumps({"step": step, "receipt_sha256": digest}) + "\n")
                    sys.stdout.flush()
                if exit_code is not None:
                    if exit_code:
                        raise subprocess.CalledProcessError(exit_code, command)
                    if newest != final_step:
                        raise ValueError("Halo exited without the required final checkpoint")
                    return
                time.sleep(2)
        finally:
            if training.poll() is None:
                training.terminate()
                try:
                    training.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    training.kill()
                    training.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--preflight-sha256", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--durable", type=Path, help="Fresh subdirectory on private durable storage.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--save-every", type=int, default=4)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--resume-receipt-sha256")
    parser.add_argument("--restore-only", action="store_true", help="Verify and restore on CPU without training.")
    args = parser.parse_args()
    if bool(args.resume_from) != bool(args.resume_receipt_sha256):
        parser.error("Resume requires its snapshot and independently recorded receipt SHA-256")
    if args.restore_only and args.resume_from is None:
        parser.error("--restore-only requires a recorded resume snapshot")
    if not args.restore_only and args.durable is None:
        parser.error("Training requires a fresh --durable directory for its checkpoint snapshots")
    if not args.restore_only and torch.cuda.device_count() != 1:
        parser.error("The pilot worker requires exactly one visible CUDA device")
    prepare_pilot_config(
        args.dataset, args.preflight_sha256, args.run_dir, seed=args.seed, steps=args.steps, save_every=args.save_every
    )
    command = [sys.executable, "-m", "scripts.training.sft", str(args.run_dir / "training.yaml")]
    previous_step = 0
    if args.resume_from is not None:
        recovered = restore_recovery(args.run_dir, args.resume_from, args.resume_receipt_sha256)
        if args.restore_only:
            sys.stdout.write(str(recovered) + "\n")
            return
        previous_step = int(recovered.name.removeprefix("checkpoint-"))
        if previous_step >= args.steps:
            parser.error("The recovered checkpoint already reached the selected final step")
        command.append(f"--resume_from_checkpoint={recovered}")
    args.durable.mkdir(mode=0o700)
    train_and_publish(command, args.run_dir, args.durable, args.steps, previous_step=previous_step)


if __name__ == "__main__":
    main()
