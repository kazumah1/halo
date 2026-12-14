import json
import subprocess
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest

from projects.eeg.lab import ministral_judge as judge

REPORT = (
    json.dumps(
        {
            "arms": {"base": {"complete": 2, "pairs": 5, "solve": 7, "requests": 10}},
            "general": {"base": {"math": {"correct": 1, "total": 3}, "tools": {"correct": 2, "total": 3}}},
        },
        indent=2,
    )
    + "\n"
)


@pytest.fixture
def calls(tmp_path, monkeypatch):
    commands = []

    def run(cmd, **kwargs):
        commands.append(cmd)
        if "generate" in cmd:
            adapter = Path(next(arg.removesuffix(":/adapter:ro") for arg in cmd if arg.endswith(":/adapter:ro")))
            assert {p.name: p.read_bytes() for p in adapter.iterdir()} == {
                "adapter_config.json": b"config",
                "adapter_model.safetensors": b"weights",
            }
            (tmp_path / "answers.jsonl").write_text("inert response")
        return subprocess.CompletedProcess(cmd, 0, stdout=REPORT if "score" in cmd else "")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(judge, "mkdtemp", lambda **kwargs: str(tmp_path))
    monkeypatch.setattr(judge, "urlopen", lambda *a, **kw: pytest.fail("Unexpected download"))
    return commands


@pytest.mark.parametrize("cached", [True, False])
def test_regrade_uses_only_cpu_offline_scorer(tmp_path, calls, capsys, cached, monkeypatch):
    answers = tmp_path / "saved responses.jsonl"
    answers.write_text("inert response")
    if not cached:
        run = subprocess.run

        def cache_miss(cmd, **kwargs):
            result = run(cmd, **kwargs)
            if "inspect" in cmd:
                result.returncode = 1
            return result

        monkeypatch.setattr(subprocess, "run", cache_miss)

    judge.main(["--answers", str(answers)])
    assert calls[0] == ["docker", "image", "inspect", judge.IMAGE]
    assert calls[1:-1] == ([] if cached else [["docker", "pull", "--platform", "linux/amd64", judge.IMAGE]])
    cmd = calls[-1]
    assert cmd[:3] == ["docker", "run", "--rm"]
    assert cmd[-5:] == [judge.IMAGE, "-m", "projects.eeg.lab.ministral_confirm", "score", "/answers.jsonl"]
    assert "--gpus" not in cmd and "--pull=never" in cmd and "--read-only" in cmd
    for flag, value in (
        ("--network", "none"),
        ("--memory", "1850m"),
        ("--cpus", "2"),
        ("--pids-limit", "80"),
        ("--cap-drop", "ALL"),
        ("--security-opt", "no-new-privileges"),
        ("--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=64m"),
    ):
        assert cmd[cmd.index(flag) + 1] == value
    mounts = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "-v"]
    assert f"{answers.resolve()}:/answers.jsonl:ro" in mounts
    assert all(m.endswith(":ro") for m in mounts)
    assert (tmp_path / "report.json").read_text() == REPORT
    summary = capsys.readouterr().out
    assert "base: 2/5 complete pairs, 7/10 requests solved" in summary
    assert "base: 3/6 general probes correct" in summary


@pytest.mark.parametrize("local", [True, False])
def test_generate_once_with_verified_adapter_then_grade(tmp_path, calls, monkeypatch, local):
    lock = tmp_path / "confirm-lock.json"
    lock.write_text(json.dumps({key: sha256(key.encode()).hexdigest() for key in ("weights", "config")}))
    monkeypatch.setattr(judge, "ROOT", tmp_path)
    monkeypatch.setattr(judge, "LOCK", lock)
    files = {"adapter_config.json": b"config", "adapter_model.safetensors": b"weights"}
    if local:
        for name, data in files.items():
            (tmp_path / name).write_bytes(data)
        judge.main(["--local-adapter", str(tmp_path)])
    else:
        urls = {f"https://huggingface.co/kazumah/halo-eeg-ministral/resolve/main/{k}": v for k, v in files.items()}
        monkeypatch.setattr(judge, "urlopen", lambda url, timeout: BytesIO(urls.pop(url)))
        judge.main([])
        assert not urls
    generate, inspect, score = calls
    assert generate[-7:] == [
        judge.IMAGE,
        "-m",
        "projects.eeg.lab.ministral_confirm",
        "generate",
        "/out/answers.jsonl",
        "--adapter",
        "/adapter",
    ]
    assert generate[generate.index("--gpus") + 1] == "1"
    assert "HF_HUB_DISABLE_IMPLICIT_TOKEN=1" in generate
    assert f"{tmp_path}:/out" in generate
    assert "inspect" in inspect
    assert f"{tmp_path.resolve()}/answers.jsonl:/answers.jsonl:ro" in score
    assert score[-2:] == ["score", "/answers.jsonl"]


def test_wrong_adapter_fails_before_running_docker(tmp_path, calls):
    (tmp_path / "adapter_config.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch for adapter_config.json"):
        judge.main(["--local-adapter", str(tmp_path)])
    assert not calls


def test_retrain_requires_matching_receipt_and_distinguishes_new_weights(tmp_path, calls, monkeypatch):
    root = tmp_path / "seed-42"
    adapter = root / "serving/adapter"
    adapter.mkdir(parents=True)
    (root / "state").mkdir()
    trainer = b'{"global_step":256}'
    (root / "state/trainer_state.json").write_bytes(trainer)
    reference = json.loads(judge.REFERENCE.read_bytes())
    for name, data in (("adapter_config.json", b"config"), ("adapter_model.safetensors", b"weights")):
        (adapter / name).write_bytes(data)
    config = sha256(b"config").hexdigest()
    weights = sha256(b"weights").hexdigest()
    reference["adapter"]["adapter_config.json"] = config
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps(reference))
    monkeypatch.setattr(judge, "REFERENCE", frozen)
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"config": config, "weights": "different"}))
    monkeypatch.setattr(judge, "LOCK", lock)
    monkeypatch.setattr(judge, "ROOT", tmp_path)
    reference["trainer_state_sha256"] = sha256(trainer).hexdigest()
    reference["adapter"]["adapter_model.safetensors"] = weights

    def write(seed):
        raw = json.dumps(reference | {"seed": seed}).encode()
        (root / "serving/checkpoint.json").write_bytes(raw)
        (root / "complete.json").write_text(json.dumps({"step": 256, "receipt_sha256": sha256(raw).hexdigest()}))

    write(43)
    with pytest.raises(ValueError, match="recipe"):
        judge.main(["--retrained", str(root)])
    write(42)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        judge.main(["--local-adapter", str(adapter)])
    assert not calls
    judge.main(["--retrained", str(root)])
    assert calls[0][-2:] == ["--retrained-sha256", weights]
    assert json.loads((tmp_path / "retrained.json").read_text()) == reference


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
