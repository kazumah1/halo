import argparse
import json
import subprocess
from hashlib import sha256

import pytest

from projects.eeg.halo import replay_sealed_on_node as replay


@pytest.mark.parametrize("mode", ("complete", "check-only", "failed-arm"))
def test_replay_lifecycle(tmp_path, monkeypatch, mode):
    image = "public.ecr.aws/whitecircle/halo@sha256:" + "a" * 64
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    cohort = inputs / "cohort"
    cohort.mkdir()
    freeze = inputs / "freeze.json"
    freeze.touch()
    (inputs / "isolation.json").touch()
    repetitions = []
    for seed in (42, 43, 44):
        bundle = f"{seed}/serving"
        state = f"{seed}/state"
        (inputs / bundle).mkdir(parents=True)
        (inputs / state).mkdir()
        (inputs / state / "inputs.json").touch()
        (inputs / state / "training.yaml").touch()
        repetitions.append(
            {
                "archive": f"rep-{seed}",
                "bundle": bundle,
                "run_inputs": state,
                "receipt_sha256": f"{seed:064x}",
                "training_seed": seed,
                "sampling_seed": seed + 1000,
            }
        )
    protocol = inputs / "protocol.json"
    protocol.write_text(
        json.dumps(
            {
                "base_alias": "eeg-base",
                "candidate_commit": "a" * 40,
                "evaluator_image": image,
                "max_workers": 4,
                "repetitions": repetitions,
                "sealed_isolation": {"path": "isolation.json"},
                "server_argv": [image, "--", "vllm", "serve", "Qwen/Qwen3-4B-Instruct-2507"],
                "split": "blind_test",
            }
        )
    )
    args = argparse.Namespace(
        protocol=protocol,
        protocol_sha256=sha256(protocol.read_bytes()).hexdigest(),
        cohort=cohort,
        freeze=freeze,
        scratch=tmp_path / "outputs",
        evaluator_projection=None,
        check_only=mode == "check-only",
    )
    calls, cleanup = [], []

    def fake_docker(*command):
        calls.append(command)
        if "projects.eeg.halo.evaluate" in command and mode == "failed-arm":
            raise subprocess.CalledProcessError(1, command)
        if "/output/report.json" in command:
            (args.scratch / "report.json").write_text("{}\n")

    def fake_subprocess(command, **_kwargs):
        cleanup.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(replay, "docker_run", fake_docker)
    monkeypatch.setattr(replay, "archive_checkout", lambda _repo, _rev, dest, _paths=(): dest.mkdir())
    monkeypatch.setattr(replay, "wait_for_server", lambda _server: None)
    monkeypatch.setattr(replay, "query_gpus", lambda _server: [{"model": "NVIDIA H200", "driver": "test"}])
    monkeypatch.setattr(replay.subprocess, "check_output", lambda *_args, **_kwargs: "b" * 40)
    monkeypatch.setattr(replay.subprocess, "run", fake_subprocess)

    if mode == "failed-arm":
        with pytest.raises(subprocess.CalledProcessError):
            replay.run(args)
    else:
        replay.run(args)

    stages = [command[command.index("-m") + 1] for command in calls if "-m" in command]
    assert stages[:4] == ["projects.eeg.halo.node_score"] * 3 + ["projects.eeg.halo.repeated_comparison"]
    execution = args.scratch / "replay-execution.json"
    if mode == "check-only":
        assert len(calls) == 4
        assert not cleanup and not execution.exists()
    else:
        assert [parts[1] for parts in cleanup] == ["stop", "logs", "rm", "network"]
        assert cleanup[-1][2] == "rm"
        assert execution.exists() == (mode == "complete")
    if mode != "complete":
        return
    native = [command for command in calls if "projects.eeg.halo.evaluate" in command]
    assert stages[4:] == ["projects.eeg.halo.evaluate"] * 6 + ["projects.eeg.halo.repeated_comparison"]
    assert [command[command.index("--model") + 1] for command in native] == [
        alias for rep in repetitions for alias in ("eeg-base", "eeg-sft-" + rep["receipt_sha256"])
    ]
    report = json.loads(execution.read_bytes())
    assert report["protocol_sha256"] == args.protocol_sha256
    assert report["report_sha256"] == sha256((args.scratch / "report.json").read_bytes()).hexdigest()
    assert report["gpus"] == [{"model": "NVIDIA H200", "driver": "test"}]
    assert report["wall_seconds"] >= 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
