"""Check the fixed-step adapter handoff and interrupted-save exclusions."""

import json
import subprocess
import sys
from hashlib import sha256
from shutil import copyfile

import numpy as np
import pytest

sft_checkpoint = pytest.importorskip("projects.eeg.halo.sft_checkpoint", exc_type=ModuleNotFoundError)
sft_worker = pytest.importorskip("projects.eeg.halo.sft_worker", exc_type=ModuleNotFoundError)

BASE = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


@pytest.fixture
def pilot(tmp_path):
    safetensors = pytest.importorskip("safetensors.numpy")
    run = tmp_path / "pilot"
    checkpoint = run / "checkpoints/checkpoint-24"
    checkpoint.mkdir(parents=True)
    config = {
        "output_dir": str(run / "checkpoints"),
        "seed": 42,
        "max_steps": 24,
        "lora_r": 2,
        "lora_alpha": 4,
        "lora_target_modules": ["q_proj"],
        "model_name_or_path": BASE,
        "model_revision": REVISION,
    }
    cfg = json.dumps(config).encode()
    (run / "training.yaml").write_bytes(cfg)
    (run / "inputs.json").write_text(
        json.dumps(
            {
                "training_config_sha256": sha256(cfg).hexdigest(),
                "model_revision": REVISION,
            }
        )
    )
    (checkpoint / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 2,
                "lora_alpha": 4,
                "target_modules": ["q_proj"],
                "base_model_name_or_path": BASE,
                "revision": REVISION,
            }
        )
    )
    safetensors.save_file(
        {
            "base_model.model.layers.0.q_proj.lora_A.weight": np.ones((2, 4), np.float32),
            "base_model.model.layers.0.q_proj.lora_B.weight": np.ones((4, 2), np.float32),
        },
        checkpoint / "adapter_model.safetensors",
    )
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 24}))
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
        (checkpoint / name).write_bytes(b"fixture sidecar")
    return run, checkpoint


def test_freeze_uses_the_requested_checkpoint_and_exports_only_serving_files(pilot, tmp_path):
    run, checkpoint = pilot
    (checkpoint.parent / "checkpoint-28").mkdir()
    serving = tmp_path / "serving"
    info = sft_checkpoint.freeze_pilot_checkpoint(run, 24, serving)
    assert info["step"] == 24 and info["model_revision"] == REVISION
    assert set(info["resume_state"]) == {"trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth"}
    assert {path.name for path in (serving / "adapter").iterdir()} == {
        "adapter_config.json",
        "adapter_model.safetensors",
    }
    digest = sha256((serving / "checkpoint.json").read_bytes()).hexdigest()
    assert sft_checkpoint.verify_pilot_adapter(serving, digest) == info
    assert sft_checkpoint.verify_pilot_resume(run, serving, digest) == checkpoint
    (checkpoint / "optimizer.pt").write_bytes(b"changed state")
    with pytest.raises(ValueError, match="resume state differs"):
        sft_checkpoint.verify_pilot_resume(run, serving, digest)
    adapter = serving / "adapter/adapter_model.safetensors"
    adapter.write_bytes(adapter.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="adapter_model.safetensors"):
        sft_checkpoint.verify_pilot_adapter(serving, digest)


@pytest.mark.parametrize("missing", ["trainer_state.json", "optimizer.pt", "rng_state.pth"])
def test_freeze_rejects_a_partial_checkpoint(pilot, tmp_path, missing):
    run, checkpoint = pilot
    (checkpoint / missing).unlink()
    output = tmp_path / "serving"
    with pytest.raises(ValueError, match=missing):
        sft_checkpoint.freeze_pilot_checkpoint(run, 24, output)
    assert not output.exists()


def _prepared_copy(run, target):
    target.mkdir()
    for name in ("inputs.json", "training.yaml"):
        copyfile(run / name, target / name)


def test_recovery_restores_checkpoint_and_refuses_corrupted_state(pilot, tmp_path):
    run, checkpoint = pilot
    snapshot = tmp_path / "durable"
    digest = sft_worker.publish_recovery(run, 24, snapshot)
    other = tmp_path / "restored"
    _prepared_copy(run, other)
    recovered = sft_worker.restore_recovery(other, snapshot, digest)
    assert {file.name: file.read_bytes() for file in recovered.iterdir()} == {
        file.name: file.read_bytes() for file in checkpoint.iterdir()
    }
    altered = tmp_path / "altered"
    _prepared_copy(run, altered)
    (snapshot / "state/optimizer.pt").write_bytes(b"other optimizer")
    with pytest.raises(ValueError, match="transfer changed optimizer"):
        sft_worker.restore_recovery(altered, snapshot, digest)
    assert not (altered / "checkpoints/checkpoint-24").exists()


def test_incomplete_recovery_and_changed_training_config_are_refused(pilot, tmp_path):
    run, _ = pilot
    snapshot = tmp_path / "durable"
    digest = sft_worker.publish_recovery(run, 24, snapshot)
    other = tmp_path / "restored"
    _prepared_copy(run, other)
    (other / "training.yaml").write_text("changed recipe")
    with pytest.raises(ValueError, match="same audited data"):
        sft_worker.restore_recovery(other, snapshot, digest)
    (snapshot / "complete.json").unlink()
    with pytest.raises(ValueError, match="snapshot is incomplete"):
        sft_worker.restore_recovery(other, snapshot, digest)


def test_worker_retains_committed_checkpoint_when_child_fails(pilot, tmp_path):
    run, checkpoint = pilot
    earlier = checkpoint.parent / "checkpoint-4"
    checkpoint.rename(earlier)
    (earlier / "trainer_state.json").write_text('{"global_step": 4}')
    checkpoint.mkdir()
    durable = tmp_path / "durable"
    durable.mkdir()
    command = [sys.executable, "-c", "raise SystemExit(7)"]
    with pytest.raises(subprocess.CalledProcessError) as error:
        sft_worker.train_and_publish(command, run, durable, 24)
    assert error.value.returncode == 7
    assert {path.name for path in durable.iterdir()} == {"step-4"}
    snap = durable / "step-4"
    digest = json.loads((snap / "complete.json").read_bytes())["receipt_sha256"]
    other = tmp_path / "restored"
    _prepared_copy(run, other)
    assert sft_worker.restore_recovery(other, snap, digest).name == "checkpoint-4"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
