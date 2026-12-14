"""A local release fixture with scripted responses. No Docker or network."""

import json
import shlex
from hashlib import sha256

import pytest

from projects.eeg.lab import holdout, panels, report, reproduce, run, task


def _write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(value)
    return sha256(path.read_bytes()).hexdigest()


def _bundle(path, arm):
    files = {
        name: _write(path / "adapter" / name, arm) for name in ("adapter_config.json", "adapter_model.safetensors")
    }
    return _write(path / "checkpoint.json", task.encode({"adapter": files}))


@pytest.fixture
def kit(tmp_path, monkeypatch):
    fixed = tmp_path / "fixed"
    cases = holdout.cases(672041)[:48]
    manifest = task.encode({"visual": {"n": len(cases), "sha256": panels.digest(cases)}})
    _write(fixed / "visual.jsonl", "".join(task.encode(c) + "\n" for c in cases))
    _write(fixed / "panels.json", manifest)
    _write(tmp_path / "frozen", manifest)
    monkeypatch.setattr(report, "MANIFEST", tmp_path / "frozen")
    monkeypatch.setattr(reproduce, "PINS", tmp_path / "pins")
    pins = {}
    for arm, folder in dict(reproduce.SERVING, spectral="primary").items():
        digest = _bundle(tmp_path / folder, arm)
        monkeypatch.setitem(report.ALIASES, arm, "eeg-sft-" + digest)
        if arm != "spectral":
            pins[folder + "/checkpoint.json"] = digest
    for group in reproduce.GROUPS:
        pins[f"answers/{group}.jsonl"] = _write(tmp_path / f"answers/{group}.jsonl", "placeholder")
    _write(reproduce.PINS, "".join(f"{v}  {k}\n" for k, v in pins.items()))
    return tmp_path


def test_regrade_and_collect(kit, monkeypatch, capsys):
    def scripted(job, url, auth):
        assert url == "http://127.0.0.1:8000/v1" and not auth
        return job[0] | {"text": "invalid", "finish": "stop", "usage": {}, "transport_retries": 0}

    monkeypatch.setattr(run, "generate", scripted)
    fresh = kit / "fresh"
    for group in reproduce.GROUPS:
        reproduce.main([str(kit), str(fresh), "--collect", group])
    output = kit / "scores"
    reproduce.main([str(kit), str(output), "--fresh", str(fresh)])
    assert "User-supplied" in capsys.readouterr().out
    result = json.loads(output.read_bytes())
    assert result["models"] == report.ALIASES
    assert result["panels"]["visual"]["table"]["arms"]["base"]["parse_errors"] == 144
    (kit / "answers").rename(kit / "unused")
    fresh.rename(kit / "answers")
    released = kit / "release"
    with pytest.raises(ValueError, match="Digest mismatch"):
        reproduce.main([str(kit), str(released)])
    assert not released.exists()
    _write(
        reproduce.PINS,
        "".join(
            f"{sha256((kit / name).read_bytes()).hexdigest()}  {name}\n"
            for _, name in (line.split() for line in reproduce.PINS.read_text().splitlines())
        ),
    )
    reproduce.main([str(kit), str(released)])
    assert "Verified release" in capsys.readouterr().out
    assert released.read_bytes() == output.read_bytes()


@pytest.mark.parametrize(
    "file",
    [
        "control/candidate/serving/checkpoint.json",
        "candidate/serving/adapter/adapter_model.safetensors",
        "answers/large.jsonl",
    ],
)
def test_reject_changed_evidence(kit, file):
    _write(kit / file, "changed")
    with pytest.raises(ValueError, match="Digest mismatch"):
        reproduce.verify(kit, True)


def test_server_commands(kit, capsys):
    for group in reproduce.GROUPS:
        extra = ["--spectral", str(kit / "primary")] if group == "qwen" else []
        reproduce.main([str(kit), "--server", group, *extra])
        cmd = shlex.split(capsys.readouterr().out)
        assert "127.0.0.1:8000:8000" in cmd
        if group == "large":
            assert "--enable-lora" not in cmd and "--enforce-eager" in cmd
            assert cmd[cmd.index("--served-model-name") + 1] == "eeg-large"
        else:
            assert cmd[cmd.index("--lora-modules") + 1 :] == [
                f"{report.ALIASES[arm]}=/locked/{arm}/serving/adapter"
                for arm in reproduce.GROUPS[group]
                if arm != "base"
            ]
    _write(kit / "primary/checkpoint.json", "changed")
    with pytest.raises(ValueError, match="Digest mismatch"):
        reproduce.main([str(kit), "--server", "qwen", "--spectral", str(kit / "primary")])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
