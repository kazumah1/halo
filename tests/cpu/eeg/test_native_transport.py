"""Local scripted HTTP tests for the synthetic-only checklist bridge."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path

import pytest

from projects.eeg.evaluation.checklist import locked_checklist_prompt
from projects.eeg.lab import native_transport as native


def _body(**updates):
    request = {
        "model": "openai/gpt-5.4",
        "seed": 1042,
        "messages": [
            {"role": "system", "content": locked_checklist_prompt("v4")},
            {"role": "user", "content": "Scripted case."},
        ],
        "tools": [{"type": "function", "function": {"name": "inspect_recording"}}],
    }
    return json.dumps(request | updates, indent=2).encode()


def _post(server, body):
    client = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        client.request("POST", "/v1/chat/completions", body, {"X-Dummy": "do-not-copy"})
        response = client.getresponse()
        return response.status, response.read()
    finally:
        client.close()


def test_concurrent_requests_share_one_atomic_file_and_raw_reply(tmp_path):
    body = _body()
    digest = hashlib.sha256(body).hexdigest()
    request = tmp_path / f"{digest}.request"
    reply = tmp_path / f"{digest}.reply"
    answer = b'{"choices": [{"message": {"role": "assistant", "content": "mock"}}]}\n'
    with native.serve(tmp_path, wait=3) as server, ThreadPoolExecutor(max_workers=4) as pool:
        pending = [pool.submit(_post, server, body) for _ in range(4)]
        deadline = time.monotonic() + 2
        while not request.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert request.read_bytes() == body
        before = request.stat()
        staged = tmp_path / "pending"
        staged.write_bytes(answer)
        staged.rename(reply)
        assert all(call.result() == (200, answer) for call in pending)
        assert _post(server, body) == (200, answer)
        assert request.stat().st_ino == before.st_ino
        assert set(tmp_path.iterdir()) == {request, reply}
        assert not server.failed.is_set()


@pytest.mark.parametrize("kind", ["error", "timeout", "malformed", "mismatch"])
def test_exchange_fails_closed(tmp_path, kind):
    body = _body()
    digest = hashlib.sha256(body).hexdigest()
    if kind == "error":
        (tmp_path / f"{digest}.error").write_text("host detail")
    if kind == "malformed":
        (tmp_path / f"{digest}.reply").write_text('{"choices":[]}')
    if kind == "mismatch":
        (tmp_path / f"{digest}.request").write_text("wrong bytes")
    with native.serve(tmp_path, wait=0.02) as server:
        status, response = _post(server, body)
        assert status == 400 and b"host detail" not in response
        assert server.failed.is_set()


def test_wrong_inputs_never_reach_queue(tmp_path):
    with native.serve(tmp_path, wait=0.1) as server:
        for body in (b"bad", _body(seed=7), _body(model="other"), _body(messages=[]), _body(tools=[])):
            assert _post(server, body)[0] == 400
    assert not list(tmp_path.iterdir())


def test_network_guard_checked_before_pilot(tmp_path, monkeypatch):
    monkeypatch.setattr(native, "Path", lambda path: tmp_path / path.lstrip("/"))
    net = tmp_path / "sys/class/net"
    for name, flags in [("lo", "0x9"), ("gre0", "0x80"), ("sit0", "0x0")]:
        (net / name).mkdir(parents=True)
        (net / name / "flags").write_text(flags)
    routes = tmp_path / "proc/net"
    routes.mkdir(parents=True)
    (routes / "route").write_text("header\n")
    (routes / "ipv6_route").write_text("0 00 0 00 0 ffffffff 1 0 00200200 lo\n")
    assert native._isolated()
    (routes / "route").write_text("header\neth0 00000000 0 0003 0 0 0 00000000\n")
    assert not native._isolated()
    (routes / "route").write_text("header\n")
    (routes / "ipv6_route").write_text("0 00 0 00 0 0 1 0 00000001 lo\n")
    assert not native._isolated()
    (routes / "ipv6_route").write_text("")
    (net / "gre0/flags").write_text("0x81")
    with pytest.raises(RuntimeError, match="network none"):
        native.main()


@pytest.mark.parametrize("episode", ["one", "wrong", "generation_error"])
def test_scripted_runner_enforces_pins_and_archive_completeness(tmp_path, monkeypatch, episode):
    for directory in ("pilot/trusted", "queue", "out"):
        (tmp_path / directory).mkdir(parents=True)
    monkeypatch.setattr(native, "_isolated", lambda: True)
    monkeypatch.setattr(native, "Path", lambda path: tmp_path / path.lstrip("/"))
    freeze = tmp_path / "pilot/trusted/freeze.json"
    freeze.write_text(json.dumps({"inputs": [{"task_id": "one"}]}))
    with pytest.raises(ValueError, match="frozen"):
        native.main()
    monkeypatch.setitem(native._SYNTHETIC, "freeze_sha256", hashlib.sha256(freeze.read_bytes()).hexdigest())
    monkeypatch.setattr(native, "verify_pilot_bundle", lambda pilot, pin: native._SYNTHETIC)

    def scripted(cmd, *, check, env):
        assert check and json.loads(env["HALO_EVAL_EXTRA_BODY"]) == {"seed": 1042}
        assert cmd[1:4] == ["-m", "projects.eeg.halo.evaluate", "--checklist-control"]
        assert all("checkpoint" not in arg for arg in cmd)
        assert cmd[cmd.index("--base_url") + 1].startswith("http://127.0.0.1:")
        assert cmd[cmd.index("--max_workers") + 1] == "4"
        assert cmd[cmd.index("--model") + 1] == "openai/gpt-5.4"
        Path(cmd[cmd.index("--output_path") + 1]).write_text("{}")
        row = {
            "type": "episode",
            "id": "wrong" if episode == "wrong" else "one",
            "generation_error": "host error" if episode == "generation_error" else None,
        }
        Path(cmd[cmd.index("--save_trajectories") + 1]).write_text('{"type":"meta"}\n' + json.dumps(row) + "\n")

    monkeypatch.setattr(native.subprocess, "run", scripted)
    if episode != "one":
        with pytest.raises(ValueError, match="Incomplete"):
            native.main()
        assert not (tmp_path / "out/run.json").exists()
        return
    native.main()
    receipt = json.loads((tmp_path / "out/run.json").read_bytes())
    assert receipt["requested_seed"] == 1042
    assert receipt["archive_sha256"].keys() == {"checklist-results.json", "checklist-trajectories.jsonl"}
    with pytest.raises(FileExistsError):
        native.main()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
