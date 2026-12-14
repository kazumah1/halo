"""Replay the paired protocol without a GPU, network or executing any model output."""

import json
import subprocess
from hashlib import sha256
from types import SimpleNamespace

import pytest

from projects.eeg.lab import ministral_confirm, program_run, task, unified_panel
from projects.eeg.lab import unified_judge as judge


def test_remix_is_paired_and_restores_original():
    original = json.loads(unified_panel.VOICE.read_bytes())
    seed = 20261213
    rows = list(judge._rename(original, seed))
    assert len({r[k] for r in rows for k in ("first", "second")}) == 96
    assert rows != list(judge._rename(original, seed + 1))
    with judge._panel(seed) as (panel, controls):
        assert json.loads(panel.VOICE.read_bytes()) == rows
        assert len(panel.clusters()) == 16
        jobs = panel.requests()
        assert len(jobs) == 1728
        assert [b for _, b in jobs] == [b for _, b in controls.requests("base")]
        for i, row in enumerate(rows):
            assert row["request"] == original[i]["request"]
            assert row["stat"] == original[i]["stat"]
            assert {row["first"], row["second"]} <= {t[1] for t in panel.tables(i)[0]}
    assert unified_panel.freeze() == json.loads(unified_panel.LOCK.read_bytes())


def test_generation_pins_and_splits(tmp_path, monkeypatch):
    def generate(adapter, path, *, requests, retrained_sha256):
        assert adapter == tmp_path
        assert retrained_sha256 == judge.WEIGHTS
        with path.open("x") as output:
            for meta, _ in requests:
                output.write(task.encode(meta | {"text": "inert", "finish": "length"}) + "\n")

    monkeypatch.setattr(ministral_confirm, "generate", generate)
    marker = tmp_path / "checkpoint.json"
    marker.write_bytes(b"fixture")
    args = ["--generate-only", str(tmp_path), "--local-adapter", str(tmp_path)]
    with pytest.raises(ValueError, match="published"):
        judge.main(args)
    monkeypatch.setattr(judge, "RECEIPT", judge._digest(marker))
    judge.main(args)
    with judge._panel(None) as (panel, controls):
        for arm, expected in (("train42", panel.requests()), ("base", controls.requests("base"))):
            rows = list(program_run.verify(tmp_path / f"{arm}.jsonl", expected))
            assert len(rows) == 1728
            assert {row["repetition"] for row in rows} == {1, 2, 3}
            assert {row["finish"] for row in rows} == {"length"}


def test_answers_only_in_offline_worker(tmp_path, monkeypatch):
    report = {"arms": {arm: {"scores": {"all": {"complete": 0}}} for arm in judge.ARMS}}
    commands = []

    def docker(args, **kwargs):
        assert args[0] == "docker"
        if args[1] == "run":
            commands.append(args)
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(report))

    monkeypatch.setattr(judge.subprocess, "run", docker)
    out = tmp_path / "out"
    for arm in judge.ARMS:
        (tmp_path / f"{arm}.jsonl").touch()
    judge.main(["--answers", str(tmp_path), "--output", str(out), "--fresh-seed", "37"])
    [cmd] = commands
    assert cmd[-3:] == ["--offline-worker", "--fresh-seed", "37"]
    assert cmd[cmd.index("--network") + 1] == "none"
    assert "--read-only" in cmd and "--gpus" not in cmd
    assert all(cmd[i + 1].endswith(":ro") for i, arg in enumerate(cmd) if arg == "-v")
    assert json.loads((out / "report.json").read_bytes()) == report


def test_only_readonly_worker_with_inactive_tunnels_is_accepted(monkeypatch, tmp_path):
    monkeypatch.setattr(judge, "Path", lambda root, *parts: tmp_path.joinpath(root.lstrip("/"), *parts))
    monkeypatch.setattr(judge.socket, "if_nameindex", lambda: [(1, "lo"), (2, "gre0")])
    stat = SimpleNamespace(f_flag=judge.os.ST_RDONLY)
    monkeypatch.setattr(judge.os, "statvfs", lambda _: stat)
    flags = tmp_path / "sys/class/net/gre0/flags"
    flags.parent.mkdir(parents=True)
    flags.write_text("0x80")
    assert not judge._offline()
    (tmp_path / ".dockerenv").touch()
    assert judge._offline()
    stat.f_flag = 0
    assert not judge._offline()
    stat.f_flag = judge.os.ST_RDONLY
    flags.write_text("0x81")
    with pytest.raises(RuntimeError, match="network-disabled"):
        judge.main(["--offline-worker"])


def test_trusted_retrain_checks_final_step_and_receipt(tmp_path, monkeypatch):
    state = tmp_path / "state"
    serving = tmp_path / "serving"
    state.mkdir()
    serving.mkdir()
    (state / "preflight.json").write_bytes(b"audit")
    monkeypatch.setattr(judge, "PREFLIGHT", judge._digest(state / "preflight.json"))
    trainer = state / "trainer_state.json"
    trainer.write_text(json.dumps({"global_step": 768}))
    receipt = serving / "checkpoint.json"
    receipt.write_text(
        json.dumps(
            {
                "step": 768,
                "seed": 42,
                "training_config_sha256": judge._digest(
                    judge.ROOT / "examples/sft/ministral3/ministral-3b-eeg-unified-42.yaml"
                ),
                "trainer_state_sha256": judge._digest(trainer),
                "preflight_sha256": judge.PREFLIGHT,
                "adapter": {"adapter_model.safetensors": "fresh"},
            }
        )
    )
    (tmp_path / "complete.json").write_text(json.dumps({"step": 768, "receipt_sha256": judge._digest(receipt)}))
    assert judge._weights(serving, True) == "fresh"
    trainer.write_text(json.dumps({"global_step": 767}))
    with pytest.raises(ValueError, match="retrain"):
        judge._weights(serving, True)


@pytest.mark.parametrize("check", [True, False])
def test_preflight_mounts_as_host_user(tmp_path, monkeypatch, check):
    for name in judge.FILES:
        (tmp_path / name).touch()
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(judge, "PREFLIGHT", sha256(b"audit").hexdigest())
    monkeypatch.setattr(judge.os, "getuid", lambda: 1001)
    monkeypatch.setattr(judge.os, "getgid", lambda: 1002)

    def docker(*args):
        assert args[args.index("--user") + 1] == "1001:1002"
        assert "HOME=/tmp" in args and "HF_HOME=/tmp/hf" in args
        assert f"{out}:/scratch" in args and f"{out}:/checkpoints" in args
        if check:
            assert "--gpus" not in args and args[args.index("--network") + 1] == "none"
            assert args[-2:] == ("/tokenizer", "42")
        else:
            assert args[args.index("--gpus") + 1] == "1"
            assert args[-4:] == ("/tokenizer", "42", "--train-with-preflight", judge.PREFLIGHT)
        (out / "ministral").mkdir()
        (out / "ministral/preflight.json").write_bytes(b"audit")

    monkeypatch.setattr(judge, "docker_run", docker)
    judge._fit(out, tmp_path, check)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
