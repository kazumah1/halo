"""Mock-only tests for teacher plumbing: request canonicalization, cache, spend guard, HTTP client."""

import http.server
import json
import threading

import pytest

from projects.eeg.data.teacher import (
    AssistantTurn,
    CachedTeacher,
    OpenAICompatibleTeacher,
    SpendGuard,
    TeacherError,
    TeacherRequest,
    TransientTeacherError,
)

from ._teacher_support import REQUEST_TEMPLATE


def _request(messages, seed=0):
    return TeacherRequest(
        provider=REQUEST_TEMPLATE["provider"],
        model=REQUEST_TEMPLATE["model"],
        messages=messages,
        tools=[{"type": "function", "function": {"name": "inspect_recording"}}],
        temperature=0.0,
        top_p=1.0,
        max_tokens=64,
        seed=seed,
    )


def _tool_msg(text):
    return {"role": "tool", "content": text, "tool_call_id": "c1", "name": "summarize_qc"}


class _StaticTeacher:
    def __init__(self, turn):
        self.turn = turn
        self.calls = 0

    def complete(self, request):
        self.calls += 1
        return self.turn


def test_request_key_canonicalizes_episode_ids():
    qc_a, qc_b = "a" * 32, "b" * 32
    plan_a, plan_b = "c" * 32, "d" * 32
    msgs_a = [
        {"role": "system", "content": "s"},
        _tool_msg(json.dumps({"qc_id": qc_a})),
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "x",
                    "type": "function",
                    "function": {"name": "commit_plan", "arguments": json.dumps({"qc_id": qc_a, "plan_id": plan_a})},
                }
            ],
        },
        _tool_msg(json.dumps({"plan_id": plan_a})),
    ]
    msgs_b = [
        {"role": "system", "content": "s"},
        _tool_msg(json.dumps({"qc_id": qc_b})),
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "x",
                    "type": "function",
                    "function": {"name": "commit_plan", "arguments": json.dumps({"qc_id": qc_b, "plan_id": plan_b})},
                }
            ],
        },
        _tool_msg(json.dumps({"plan_id": plan_b})),
    ]
    key_a, map_a = _request(msgs_a).request_key()
    key_b, map_b = _request(msgs_b).request_key()
    assert key_a == key_b
    assert map_a == {qc_a: "<id:0>", plan_a: "<id:1>"}
    assert map_b == {qc_b: "<id:0>", plan_b: "<id:1>"}


def test_cached_teacher_replays_with_current_ids(tmp_path):
    cached = CachedTeacher(
        _StaticTeacher(
            AssistantTurn(
                content=None,
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "compute_spectrum", "arguments": json.dumps({"plan_id": "c" * 32})},
                    }
                ],
                prompt_tokens=1,
                completion_tokens=1,
            )
        ),
        tmp_path,
    )
    id_a, id_b = "c" * 32, "e" * 32
    req_a = _request([_tool_msg(json.dumps({"plan_id": id_a}))])
    req_b = _request([_tool_msg(json.dumps({"plan_id": id_b}))])
    turn_a = cached.complete(req_a)
    assert json.loads(turn_a.tool_calls[0].function.arguments)["plan_id"] == id_a
    turn_b = cached.complete(req_b)
    assert json.loads(turn_b.tool_calls[0].function.arguments)["plan_id"] == id_b
    assert cached.stats == {"hits": 1, "misses": 1}
    assert cached.inner.calls == 1


def test_spend_guard_refuses_and_persists(tmp_path):
    ledger = tmp_path / "spend.json"
    with pytest.raises(ValueError):
        SpendGuard(ledger, authorized_cap_usd=0, max_requests=10)
    guard = SpendGuard(ledger, authorized_cap_usd=1.0, max_requests=2, usd_per_1k_prompt=1.0)
    guard.reserve()
    guard.settle(AssistantTurn(prompt_tokens=100, completion_tokens=0))
    guard2 = SpendGuard(ledger, authorized_cap_usd=1.0, max_requests=2, usd_per_1k_prompt=1.0)
    guard2.reserve()
    guard2.settle(AssistantTurn(prompt_tokens=100, completion_tokens=0))
    with pytest.raises(TeacherError):
        guard2.reserve()
    guard3 = SpendGuard(ledger, authorized_cap_usd=1.0, max_requests=5, usd_per_1k_prompt=1.0)
    assert guard3.state["requests"] == 2


class _FakeChat(http.server.BaseHTTPRequestHandler):
    status = 200
    payload = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_0",
                            "type": "function",
                            "function": {"name": "inspect_recording", "arguments": '{"recording_handle": "h"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
    }
    seen = {}

    def do_POST(self):
        _FakeChat.seen["path"] = self.path
        _FakeChat.seen["auth"] = self.headers.get("Authorization")
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeChat.seen["body"] = body
        self.send_response(_FakeChat.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(self.payload).encode())

    def log_message(self, *args):
        pass


@pytest.fixture()
def http_server(monkeypatch):
    monkeypatch.setenv("EEG_TEST_API_KEY", "sk-test-secret-123")
    server = http.server.HTTPServer(("127.0.0.1", 0), _FakeChat)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def _teacher(base_url, tmp_path, cap=5.0, max_requests=10):
    return OpenAICompatibleTeacher(
        base_url=base_url,
        model="m",
        api_key_env="EEG_TEST_API_KEY",
        spend_guard=SpendGuard(tmp_path / "ledger.json", cap, max_requests, usd_per_1k_prompt=0.5),
        timeout=5.0,
    )


def test_openai_teacher_roundtrip(http_server, tmp_path):
    teacher = _teacher(http_server, tmp_path)
    turn = teacher.complete(_request([{"role": "user", "content": "hi"}]))
    body = _FakeChat.seen["body"]
    assert body["model"] == "m" and body["tools"] and body["tool_choice"] == "auto"
    assert _FakeChat.seen["auth"] == "Bearer sk-test-secret-123"
    assert _FakeChat.seen["path"] == "/chat/completions"
    assert turn.tool_calls[0].function.name == "inspect_recording"
    assert turn.prompt_tokens == 11 and turn.completion_tokens == 7


def test_openai_teacher_error_mapping(http_server, tmp_path):
    _FakeChat.status = 429
    with pytest.raises(TransientTeacherError):
        _teacher(http_server, tmp_path / "a").complete(_request([{"role": "user", "content": "x"}]))
    _FakeChat.status = 400
    with pytest.raises(TeacherError):
        _teacher(http_server, tmp_path / "b").complete(_request([{"role": "user", "content": "x"}]))
    _FakeChat.status = 200


def test_openai_teacher_requires_guard(http_server, tmp_path):
    with pytest.raises((TypeError, ValueError)):
        OpenAICompatibleTeacher(http_server, "m", "EEG_TEST_API_KEY", None)
    teacher = _teacher(http_server, tmp_path, max_requests=1)
    teacher.complete(_request([{"role": "user", "content": "x"}]))
    with pytest.raises(TeacherError):
        teacher.complete(_request([{"role": "user", "content": "x"}]))


def test_api_key_never_written(http_server, tmp_path):
    teacher = _teacher(http_server, tmp_path)
    teacher.complete(_request([{"role": "user", "content": "x"}]))
    blob = "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())
    assert "sk-test-secret-123" not in blob


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
