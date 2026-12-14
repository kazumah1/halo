"""Guard the release packet, including anonymous downloads and fresh-cohort isolation."""

import io
import json
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

import pytest

from projects.eeg.transfer_study import blind, judge, judge_fresh, measure, replay
from projects.eeg.transfer_study.receipts import CANDIDATE, ORIGINAL


def test_fresh_and_training_workers_preserve_host_permissions(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(replay.os, "getuid", lambda: 1067)
    monkeypatch.setattr(replay.os, "getgid", lambda: 1082)
    monkeypatch.setattr(judge, "stage", lambda *args, **kwargs: None)
    monkeypatch.setattr(judge, "docker_run", lambda *args: commands.append(args))
    monkeypatch.setattr(replay, "docker_run", lambda *args: commands.append(args))
    monkeypatch.setattr(replay, "verify_panel", lambda *args: None)
    monkeypatch.setattr(replay, "panel_spec", lambda root: {})
    for flags in (["--fresh-seed", "1342", "--check-only"], ["--retrain"]):
        monkeypatch.setattr(sys, "argv", ["judge", "--output-parent", str(tmp_path), *flags])
        judge.main()

    fresh, check, train = commands
    assert "projects.eeg.transfer_study.judge_fresh" in fresh
    assert "projects.eeg.transfer_study.measure" in check
    assert "projects.eeg.halo.sft_worker" in train
    for target in ("/pilot", "/locked/original/serving", "/locked/candidate/serving"):
        assert any(arg.endswith(f":{target}:ro") for arg in check)
    for command in commands:
        assert command[command.index("--user") + 1] == "1067:1082"
        assert {"HOME=/tmp", "USER=halo", "HF_HOME=/tmp/hf", "TORCHINDUCTOR_CACHE_DIR=/tmp/inductor"} <= set(command)


def test_preflight_without_results_mount_is_read_only(tmp_path, monkeypatch):
    def verify(root, freeze, bundle, receipt):
        return {"split": "development"}, {}, {"seed": 42, "step": 24 if receipt == ORIGINAL else 64}

    monkeypatch.setattr(measure, "verify_inputs", verify)
    output = tmp_path / "missing-parent/results"
    measure.run("synthetic", output, None, ORIGINAL, CANDIDATE, pilot=tmp_path)
    assert not output.exists()


def test_receipts_and_command(tmp_path):
    assert sha256((judge.STUDY / "checkpoint.json").read_bytes()).hexdigest() == CANDIDATE
    plan = json.loads((judge.EVIDENCE / "replay-protocol.json").read_bytes())
    cmd = judge._server(plan, tmp_path)
    assert "127.0.0.1:8000:8000" in cmd
    assert cmd[cmd.index("--lora-modules") + 1 :] == [
        f"eeg-sft-{ORIGINAL}=/locked/original/serving/adapter",
        f"eeg-sft-{CANDIDATE}=/locked/candidate/serving/adapter",
    ]


@pytest.mark.parametrize("dataset", [True, False])
def test_unauthenticated_hub_download(tmp_path, monkeypatch, dataset):
    def check_url(url, timeout):
        prefix = "datasets/" if dataset else ""
        assert url == f"https://huggingface.co/{prefix}kazumah/halo-eeg-alpha/resolve/main/payload"
        assert timeout > 0
        return io.BytesIO(b"test")

    monkeypatch.setattr(judge, "urlopen", check_url)
    dst = tmp_path / "payload"
    judge._fetch("payload", dst, sha256(b"test").hexdigest(), None, dataset=dataset)
    assert dst.read_bytes() == b"test"


def test_reject_modified_download_before_extraction(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "STUDY", tmp_path)
    (tmp_path / "kit.sha256").write_text("0" * 64)
    (tmp_path / "kit.tar.gz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from the release"):
        judge.stage(tmp_path / "staged", tmp_path)


@pytest.mark.parametrize("name", ["../outside", "/outside"])
def test_reject_escaping_paths(tmp_path, monkeypatch, name):
    monkeypatch.setattr(judge, "STUDY", tmp_path)
    archive = tmp_path / "kit.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.addfile(tarfile.TarInfo(name))
    (tmp_path / "kit.sha256").write_text(sha256(archive.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="Unexpected kit entry"):
        judge.stage(tmp_path / "staged", tmp_path)


def test_fresh_seed_must_be_new(tmp_path):
    with pytest.raises(ValueError, match="fresh"):
        judge_fresh.build(tmp_path, blind.SEED)


def test_no_archived_shortcut_for_fresh_items(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["judge", "--audit", "--fresh-seed", "50", "--output", str(tmp_path / "study")])
    with pytest.raises(SystemExit) as exc:
        judge.main()
    assert exc.value.code == 2
    assert not (tmp_path / "study").exists()


def test_wording_supplement_cannot_replace_main_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "STUDY", tmp_path)
    archive = tmp_path / "wording.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.addfile(tarfile.TarInfo("existing"))
    (tmp_path / "wording.sha256").write_text(sha256(archive.read_bytes()).hexdigest())
    dest = tmp_path / "staged"
    dest.mkdir()
    (dest / "existing").write_text("checked")
    with pytest.raises(ValueError, match="Unexpected kit entry"):
        judge._unpack(dest, tmp_path, "wording")
    assert (dest / "existing").read_text() == "checked"


def test_repeat_invocations_get_separate_private_destinations(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["judge", "--output-parent", str(tmp_path), "--check-only"])
    monkeypatch.setattr(judge, "stage", lambda *args, **kwargs: None)
    calls = []
    monkeypatch.setattr(judge.replay, "run", lambda *a, **kw: calls.append((a, kw)))
    judge.main()
    judge.main()
    assert len(calls) == 2
    stderr = capsys.readouterr().err
    for (kit, mode, output, panels), kwargs in calls:
        assert mode == "check" and panels == ["synthetic"]
        assert kwargs["candidate"] == CANDIDATE
        assert kit.parent == output.parent and kit.parent.parent == tmp_path
        assert kit.parent.is_dir() and str(kit.parent) in stderr
        assert kit.parent.stat().st_mode & 0o077 == 0
    assert calls[0][0][0] != calls[1][0][0]


@pytest.mark.parametrize("bad", ["--audit", "--retrain"])
def test_retrained_cannot_reuse_archived_scores(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(sys, "argv", ["judge", "--output-parent", str(tmp_path), "--retrained", "snapshot", bad])
    with pytest.raises(SystemExit) as exc:
        judge.main()
    assert exc.value.code == 2 and not list(tmp_path.iterdir())


def _snapshot(snapshot: Path, inside: bool) -> str:
    state, serving = snapshot / "state", snapshot / "serving"
    state.mkdir(parents=True)
    (serving / "adapter").mkdir(parents=True)
    reference = judge.STUDY
    record = json.loads((reference / "checkpoint.json").read_bytes())
    inputs = json.loads((reference / "inputs.json").read_bytes())
    config = (reference / "training.yaml").read_text()
    if inside:
        base = snapshot.resolve().parent.parent
        config = config.replace("/scratch/eeg-dataset", str(base / "inputs/ready/dataset"))
        config = config.replace("/scratch/eeg-sft/checkpoints", str(base / "eeg-sft/checkpoints"))
    (state / "training.yaml").write_text(config)
    record["training_config_sha256"] = inputs["training_config_sha256"] = sha256(config.encode()).hexdigest()
    metadata = json.dumps(inputs).encode()
    (state / "inputs.json").write_bytes(metadata)
    record["training_inputs_sha256"] = sha256(metadata).hexdigest()
    config = {
        "base_model_name_or_path": record["base_model"],
        "revision": record["model_revision"],
        "r": 64,
        "lora_alpha": 128,
        "peft_type": "LORA",
        "target_modules": ["k_proj", "q_proj", "up_proj", "o_proj", "down_proj", "gate_proj", "v_proj"],
    }
    for name in record["adapter"]:
        data = json.dumps(config).encode() if name.endswith(".json") else name.encode()
        (serving / "adapter" / name).write_bytes(data)
        record["adapter"][name] = sha256(data).hexdigest()
    raw = json.dumps(record).encode()
    digest = sha256(raw).hexdigest()
    (serving / "checkpoint.json").write_bytes(raw)
    (snapshot / "complete.json").write_text(json.dumps({"step": 64, "receipt_sha256": digest}))
    return digest


@pytest.mark.parametrize("inside", [False, True])
def test_retrained_data_and_server_alias(tmp_path, monkeypatch, capsys, inside):
    snapshot = tmp_path / "seed-42/step-64"
    digest = _snapshot(snapshot, inside)
    assert digest != CANDIDATE
    monkeypatch.setattr(judge, "_unpack", lambda *a: None)
    output = tmp_path / "prepared"
    argv = ["judge", "--output", str(output), "--retrained", str(snapshot), "--print-server-command"]
    monkeypatch.setattr(sys, "argv", argv)
    judge.main()
    command = capsys.readouterr().out
    assert f"eeg-sft-{ORIGINAL}=" in command
    assert f"eeg-sft-{digest}=" in command and CANDIDATE not in command
    assert sha256((output / "inputs/candidate/serving/checkpoint.json").read_bytes()).hexdigest() == digest
    assert not (output / "inputs/candidate/state").exists()


@pytest.mark.parametrize(
    "name",
    [
        "state/training.yaml",
        "state/inputs.json",
        "serving/checkpoint.json",
        "serving/adapter/adapter_model.safetensors",
    ],
)
def test_retrained_requires_intact_files(tmp_path, name):
    snapshot = tmp_path / "seed-42/step-64"
    _snapshot(snapshot, False)
    (snapshot / name).write_bytes(b"{}")
    with pytest.raises(ValueError):
        judge._stage_retrained(tmp_path / "kit", snapshot)


def test_retrained_rejects_another_checkpoint_even_with_matching_marker(tmp_path):
    snapshot = tmp_path / "seed-42/step-64"
    _snapshot(snapshot, False)
    receipt = snapshot / "serving/checkpoint.json"
    changed = json.dumps(json.loads(receipt.read_bytes()) | {"seed": 43}).encode()
    receipt.write_bytes(changed)
    (snapshot / "complete.json").write_text(json.dumps({"step": 64, "receipt_sha256": sha256(changed).hexdigest()}))
    with pytest.raises(ValueError, match="seed 42"):
        judge._stage_retrained(tmp_path / "kit", snapshot)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
