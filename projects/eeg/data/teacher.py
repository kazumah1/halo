"""Teacher-client plumbing for demonstration generation: requests, cache, spend, HTTP transport.

Only stdlib networking; every client call requires an explicit positive authorized cap via ``SpendGuard``.
"""

import json
import os
import re
import urllib.error
import urllib.request
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

_ID_RE = re.compile(r"[0-9a-f]{32}")


def _canonical(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolCallFunction(_Strict):
    name: str
    arguments: str  # JSON text, exactly as the teacher produced it


class ToolCall(_Strict):
    id: str
    type: str
    function: ToolCallFunction


class AssistantTurn(_Strict):
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None


class TeacherRequest(_Strict):
    provider: str
    model: str
    messages: list[dict]
    tools: list[dict]
    temperature: float
    top_p: float
    max_tokens: int
    seed: int  # attempt index

    def request_key(self) -> tuple[str, dict[str, str]]:
        return request_key_and_map(self)


def _find_opaque_ids(messages: list[dict]) -> list[str]:
    """Every 32-hex ID in the conversation, in order of first appearance."""
    seen: list[str] = []
    for message in messages:
        for token in _ID_RE.findall(_canonical(message)):
            if token not in seen:
                seen.append(token)
    return seen


def _substitute_ids(data: Any, mapping: dict[str, str]) -> Any:
    text = _canonical(data)
    for old, new in mapping.items():
        text = text.replace(old, new)
    return json.loads(text)


def request_key_and_map(request: TeacherRequest) -> tuple[str, dict[str, str]]:
    """Canonical request sha256 with the episode's opaque IDs replaced by ``<id:N>``.

    Returns (key, mapping) where mapping is ``{opaque_id: "<id:N>"}`` in order of
    first appearance, so a cached response can be de-canonicalized to the current
    episode's fresh IDs.
    """
    ids = _find_opaque_ids(request.messages)
    mapping = {oid: f"<id:{i}>" for i, oid in enumerate(ids)}
    canonical = _substitute_ids(request.model_dump(), mapping)
    return sha256(_canonical(canonical).encode()).hexdigest(), mapping


class TeacherError(RuntimeError):
    """Permanent teacher failure: the request is bad or the cap was hit."""


class TransientTeacherError(TeacherError):
    """Retryable teacher failure: 429, 5xx, timeout, connection reset."""


class TeacherClient(Protocol):
    def complete(self, request: TeacherRequest) -> AssistantTurn: ...


class CachedTeacher:
    """Content-addressed response cache; keyed on the ID-canonicalized request."""

    def __init__(self, inner: TeacherClient, cache_dir: Path):
        self.inner = inner
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.stats = {"hits": 0, "misses": 0}

    def complete(self, request: TeacherRequest) -> AssistantTurn:
        key, mapping = request_key_and_map(request)
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            self.stats["hits"] += 1
            stored = json.loads(path.read_text())
            # de-canonicalize placeholders to THIS episode's IDs (current request's map)
            reverse = {ph: oid for oid, ph in mapping.items()}
            turn = _substitute_ids(stored["turn"], reverse)
            return AssistantTurn.model_validate(turn)
        self.stats["misses"] += 1
        turn = self.inner.complete(request)
        stored_turn = _substitute_ids(turn.model_dump(), mapping)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"id_map": mapping, "turn": stored_turn}, sort_keys=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(payload)
        os.replace(tmp, path)
        return turn


class SpendGuard:
    """Persisted spend ledger; refuses any request that could exceed the authorized cap."""

    def __init__(
        self,
        ledger_path: Path,
        authorized_cap_usd: float,
        max_requests: int,
        usd_per_1k_prompt: float = 0.0,
        usd_per_1k_completion: float = 0.0,
    ):
        if authorized_cap_usd <= 0:
            raise ValueError("authorized_cap_usd must be positive")
        self.ledger_path = Path(ledger_path)
        self.cap = float(authorized_cap_usd)
        self.max_requests = int(max_requests)
        self.usd_per_1k_prompt = float(usd_per_1k_prompt)
        self.usd_per_1k_completion = float(usd_per_1k_completion)
        self._load()

    def _load(self):
        if self.ledger_path.exists():
            self.state = json.loads(self.ledger_path.read_text())
        else:
            self.state = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "usd": 0.0}

    def _save(self):
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ledger_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, self.ledger_path)

    def reserve(self) -> None:
        if self.state["requests"] + 1 > self.max_requests:
            raise TeacherError(f"spend guard: request limit {self.max_requests} reached")
        if self.state["usd"] >= self.cap:
            raise TeacherError(f"spend guard: authorized cap ${self.cap} reached")

    def settle(self, turn: AssistantTurn) -> None:
        self.state["requests"] += 1
        self.state["prompt_tokens"] += turn.prompt_tokens
        self.state["completion_tokens"] += turn.completion_tokens
        self.state["usd"] += (
            turn.prompt_tokens / 1000 * self.usd_per_1k_prompt
            + turn.completion_tokens / 1000 * self.usd_per_1k_completion
        )
        self._save()


RECEIPT_CLARIFICATION = (
    "Choose the receipt from the tool that established the result. After compute_spectrum, copy its receipt_id "
    "for both an ok result and a measured abstention, including insufficient_clean_windows and unresolvable_band_power. "
    "Use summarize_qc's qc_id only when no plan was committed and that QC response itself supports the abstention."
)


def clarified_tools(tools: list[dict]) -> list[dict]:
    teacher_tools = deepcopy(tools)
    submit = next(tool["function"] for tool in teacher_tools if tool["function"]["name"] == "submit_result")
    submit["description"] += " " + RECEIPT_CLARIFICATION
    submit["parameters"]["properties"]["submission"]["properties"]["receipt_id"]["description"] = RECEIPT_CLARIFICATION
    return teacher_tools


class OpenAICompatibleTeacher:
    """Minimal OpenAI-compatible chat-completions client over stdlib urllib."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str,
        spend_guard: SpendGuard,
        timeout: float = 60.0,
    ):
        if spend_guard is None:
            raise ValueError("an explicit SpendGuard with a positive cap is required")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.guard = spend_guard
        self.timeout = timeout

    def complete(self, request: TeacherRequest) -> AssistantTurn:
        self.guard.reserve()
        body = {
            "model": self.model,
            "messages": request.messages,
            "tools": request.tools,
            "tool_choice": "auto",
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_tokens": request.max_tokens,
            "seed": request.seed,
        }
        http_req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {os.environ[self.api_key_env]}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:400]
            if exc.code == 429 or exc.code >= 500:
                raise TransientTeacherError(f"HTTP {exc.code}: {detail}") from exc
            raise TeacherError(f"HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TransientTeacherError(f"transport error: {exc}") from exc
        choice = payload["choices"][0]
        message = choice["message"]
        tool_calls = [
            ToolCall(id=tc.get("id", ""), type=tc.get("type", "function"), function=ToolCallFunction(**tc["function"]))
            for tc in message.get("tool_calls") or []
        ]
        usage = payload.get("usage") or {}
        turn = AssistantTurn(
            content=message.get("content"),
            tool_calls=tool_calls,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            finish_reason=choice.get("finish_reason"),
        )
        self.guard.settle(turn)
        return turn
