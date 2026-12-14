"""Check input parity and the handoff to the isolated scorer without executing generated text."""

import json
import subprocess

import pytest

from projects.eeg.lab import task, unified_clarity, unified_hosted, unified_node, unified_panel


def test_hosted_and_reminded_messages_match_local():
    hosted = unified_hosted.requests()
    assert task.fingerprint(hosted) == json.loads(unified_hosted.LOCK.read_bytes())
    original = {k["id"]: b["messages"] for k, b in unified_panel.requests()[:192]}
    for key, body in hosted:
        assert body["messages"] == original[key["id"]]
        assert body["max_tokens"] == 768
    seen = set()
    for key, body in unified_clarity.checked():
        name = key["id"]
        assert "-person-" not in name
        assert body["messages"] == [
            {"role": "user", "content": original[name][0]["content"] + unified_clarity.REMINDER}
        ]
        seen.add((name, key["arm"]))
    assert len(seen) == 384


def test_regrade_starts_clean_child(monkeypatch, tmp_path):
    def run(cmd, *, stdin, cwd, env, timeout):
        assert stdin == subprocess.DEVNULL
        assert str(cwd) == str(unified_node.judge.ROOT)
        assert env == {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1"}
        assert cmd[-4:] == ["--worker", str(tmp_path.resolve()), "--fresh-seed", "5"]
        assert timeout == 240
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "check_output", run)
    with pytest.raises(subprocess.CalledProcessError):
        unified_node.rescore(tmp_path, 5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
