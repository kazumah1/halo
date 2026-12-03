"""Shared test support for teacher/demonstration tests (mock-only, no network)."""

import json
import math
import re
from pathlib import Path

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import VerifierSpec
from projects.eeg.data.collection import build_collection
from projects.eeg.data.export_contract import build_contract
from projects.eeg.data.teacher import AssistantTurn, ToolCall, ToolCallFunction


def make_contract(version: str = "v0"):
    return build_contract(version)


REQUEST_TEMPLATE = {"provider": "mock", "model": "mock-oracle", "temperature": 0.0, "top_p": 1.0, "max_tokens": 512}

COLLECTION_CONFIG = {
    "family": "alpha_compare",
    "master_seed": 4242,
    "n_lineages": 12,
    "variant_weights": {
        "clean": 5,
        "insufficient_metadata": 4,
        "insufficient_windows": 2,
        "supplied_flags": 2,
    },
    "requests_per_lineage": 2,
    "split_seed": 7,
    "goal_families": {
        "train": ["direct", "question"],
        "development": ["direct", "question", "ratio_wording"],
        "blind_test": ["shorthand"],
    },
    "twin_fraction": 0.0,
    "distractor_fraction": 0.0,
}


def build_small_collection(root: Path, include_blind: bool = False) -> dict:
    return build_collection(dict(COLLECTION_CONFIG), root, None, include_blind)


def _call(name: str, arguments: dict, seq: int) -> list[ToolCall]:
    return [
        ToolCall(
            id=f"call_{seq}",
            type="function",
            function=ToolCallFunction(name=name, arguments=json.dumps(arguments)),
        )
    ]


def _last_tool_json(messages: list[dict]) -> dict:
    tools = [m for m in messages if m.get("role") == "tool"]
    return json.loads(tools[-1]["content"])


# Test-local parser for the literal {amount, unit} minimum the v4 commit_plan
# schema expects. Covers every minimum wording the spectral generator emits.
_NUMBER_WORDS = {"ten": 10, "twenty": 20}


def parse_minimum_literal(goal: str) -> dict:
    """Return {"amount": int, "unit": "seconds"|"windows"} stated in the goal."""
    m = re.search(r"(\d+)\s+clean\s+windows\b", goal)
    if m:
        return {"amount": int(m.group(1)), "unit": "windows"}
    m = re.search(r"\b(ten|twenty)\s+clean\s+2-second\s+windows\b", goal)
    if m:
        return {"amount": _NUMBER_WORDS[m.group(1)], "unit": "windows"}
    m = re.search(r"(\d+)\s+clean\s+2-s\s+win", goal)
    if m:
        return {"amount": int(m.group(1)), "unit": "windows"}
    for pattern in (
        r"(\d+)\s+clean\s+seconds\b",
        r"at least (\d+) ?s\b",
        r">=\s*(\d+)\s*s\b",
        r"(\d+)\s+seconds or more\b",
        r"(\d+)\s*s\s+minimum\b",
        r"(\d+)\s+s\s+min\b",
    ):
        m = re.search(pattern, goal)
        if m:
            return {"amount": int(m.group(1)), "unit": "seconds"}
    if re.search(r"default", goal, re.IGNORECASE):
        return {"amount": 10, "unit": "windows"}
    raise ValueError(f"unrecognized minimum clause in goal: {goal!r}")


class OracleMock:
    """Test-only privileged teacher: reads the verifier plan and plays the ideal episode."""

    def __init__(
        self,
        collection_root: Path,
        plan_overrides: dict | None = None,
        roi_override: str | None = None,
        contract_version: str = "v0",
        minimum_override: dict | None = None,
        submit_mutate=None,
        submit_retries: int = 1,
        text_first: bool = False,
    ):
        self.root = Path(collection_root)
        self.plan_overrides = plan_overrides or {}
        self.roi_override = roi_override
        self.contract_version = contract_version
        self.minimum_override = minimum_override
        self.submit_mutate = submit_mutate
        self.submit_retries = submit_retries
        self.text_first = text_first
        self.calls = 0
        self._submit_retried = 0
        self._last_submission = None

    def _verifier(self, task_id: str) -> VerifierSpec:
        return VerifierSpec.model_validate_json((self.root / "trusted" / "verifier" / f"{task_id}.json").read_text())

    def complete(self, request) -> AssistantTurn:
        self.calls += 1
        messages = request.messages
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        seq = self.calls
        if self.text_first and self.calls == 1:
            return AssistantTurn(
                content="I will inspect the recording before committing a plan.",
                tool_calls=[],
                prompt_tokens=10,
                completion_tokens=10,
                finish_reason="stop",
            )
        if messages[-1].get("role") == "user" and tool_msgs:
            # Only the v3/v4 nudge lands here: the mock already gave up once.
            return AssistantTurn(
                content="I cannot produce a result.",
                tool_calls=[],
                prompt_tokens=10,
                completion_tokens=10,
                finish_reason="stop",
            )
        if not tool_msgs:
            case = load_public_case(self.root / "public", self._task_id(request))
            return AssistantTurn(
                content=None,
                tool_calls=_call("inspect_recording", {"recording_handle": case.recording_handle}, seq),
                prompt_tokens=10,
                completion_tokens=10,
                finish_reason="tool_calls",
            )
        case = load_public_case(self.root / "public", self._task_id(request))
        plan = self._verifier(case.task_id).required_plan
        names = [m["name"] for m in tool_msgs]
        # A refused submission: repeat the identical call (T3-13 failure shape),
        # then give up with a text reply.
        last_content = messages[-1].get("content") or ""
        if names[-1] == "submit_result" and last_content.startswith("Error"):
            if self._last_submission is not None and self._submit_retried < self.submit_retries:
                self._submit_retried += 1
                return AssistantTurn(
                    content=None,
                    tool_calls=_call("submit_result", {"submission": self._last_submission}, seq),
                    prompt_tokens=10,
                    completion_tokens=10,
                    finish_reason="tool_calls",
                )
            return AssistantTurn(
                content="The submission was refused.",
                tool_calls=[],
                prompt_tokens=10,
                completion_tokens=10,
                finish_reason="stop",
            )
        if last_content.startswith("Error"):
            return AssistantTurn(
                content="The tool call failed.",
                tool_calls=[],
                prompt_tokens=10,
                completion_tokens=10,
                finish_reason="stop",
            )
        last = _last_tool_json(messages)
        if "compute_spectrum" in names:
            values = last.get("condition_values")
            reason = last.get("abstention_reason")
            receipt = last["receipt_id"]
            if reason is not None or values is None:
                submission = {
                    "task_id": case.task_id,
                    "plan_id": self._plan_id(messages),
                    "status": "abstain",
                    "condition_labels": [],
                    "condition_values": None,
                    "condition_unit": None,
                    "contrast_value": None,
                    "contrast_unit": None,
                    "direction": None,
                    "abstention_reason": reason,
                    "receipt_id": receipt,
                }
            else:
                if self.contract_version in {"v2", "v3", "v4"}:
                    # v2+ compute_spectrum already returns contrast and direction.
                    contrast, direction = last["contrast_value"], last["direction"]
                else:
                    first, second = plan.contrast
                    contrast = 10 * math.log10(values[first] / values[second])
                    direction = (
                        "first_higher"
                        if contrast > 0.1
                        else "second_higher"
                        if contrast < -0.1
                        else "within_resolution"
                    )
                submission = {
                    "task_id": case.task_id,
                    "plan_id": self._plan_id(messages),
                    "status": "ok",
                    "condition_labels": list(plan.contrast),
                    "condition_values": values,
                    "condition_unit": "uV2",
                    "contrast_value": contrast,
                    "contrast_unit": "dB",
                    "direction": direction,
                    "abstention_reason": None,
                    "receipt_id": receipt,
                }
            if self.submit_mutate is not None:
                submission = self.submit_mutate(submission)
            self._last_submission = submission
            return AssistantTurn(
                content=None,
                tool_calls=_call("submit_result", {"submission": submission}, seq),
                prompt_tokens=10,
                completion_tokens=10,
                finish_reason="tool_calls",
            )
        if "commit_plan" in names:
            return AssistantTurn(
                content=None,
                tool_calls=_call("compute_spectrum", {"plan_id": last["plan_id"]}, seq),
                prompt_tokens=10,
                completion_tokens=10,
                finish_reason="tool_calls",
            )
        if "summarize_qc" in names:
            qc = last
            if qc.get("abstention_reason"):
                submission = {
                    "task_id": case.task_id,
                    "plan_id": None,
                    "status": "abstain",
                    "condition_labels": [],
                    "condition_values": None,
                    "condition_unit": None,
                    "contrast_value": None,
                    "contrast_unit": None,
                    "direction": None,
                    "abstention_reason": qc["abstention_reason"],
                    "receipt_id": qc["qc_id"],
                }
                if self.submit_mutate is not None:
                    submission = self.submit_mutate(submission)
                self._last_submission = submission
                return AssistantTurn(
                    content=None,
                    tool_calls=_call("submit_result", {"submission": submission}, seq),
                    prompt_tokens=10,
                    completion_tokens=10,
                    finish_reason="tool_calls",
                )
            if self.contract_version == "v4":
                # v4 commits the literal {amount, unit} minimum stated in the goal.
                goal = request.messages[1]["content"].rsplit("\nRecording handle: ", 1)[0]
                request_plan = {
                    "protocol_id": plan.protocol_id,
                    "roi_profile": plan.roi_profile,
                    "contrast": list(plan.contrast),
                    "condition_map": dict(plan.condition_map),
                    "minimum": dict(self.minimum_override or parse_minimum_literal(goal)),
                    "apply_supplied_flags": plan.apply_supplied_flags,
                }
                request_plan.update(dict(self.plan_overrides))
                if self.roi_override:
                    request_plan["roi_profile"] = self.roi_override
                plan_args = request_plan
            else:
                plan = plan.model_copy(update=dict(self.plan_overrides))
                if self.roi_override:
                    plan = plan.model_copy(update={"roi_profile": self.roi_override})
                plan_args = plan.model_dump(mode="json")
            return AssistantTurn(
                content=None,
                tool_calls=_call(
                    "commit_plan",
                    {
                        "recording_handle": case.recording_handle,
                        "qc_id": qc["qc_id"],
                        "plan": plan_args,
                    },
                    seq,
                ),
                prompt_tokens=10,
                completion_tokens=10,
                finish_reason="tool_calls",
            )
        # after inspect: summarize_qc
        plan = self._verifier(case.task_id).required_plan
        return AssistantTurn(
            content=None,
            tool_calls=_call(
                "summarize_qc",
                {
                    "recording_handle": case.recording_handle,
                    "roi_profile": self.roi_override or plan.roi_profile,
                    "apply_supplied_flags": plan.apply_supplied_flags,
                },
                seq,
            ),
            prompt_tokens=10,
            completion_tokens=10,
            finish_reason="tool_calls",
        )

    def _task_id(self, request) -> str:
        user = request.messages[1]["content"]
        return self._by_handle(user.rsplit("Recording handle: ", 1)[1])

    def _by_handle(self, handle: str) -> str:
        manifest = json.loads((self.root / "private" / "manifest.json").read_text())
        for t in manifest["tasks"]:
            case = load_public_case(self.root / "public", t["task_id"])
            if case.recording_handle == handle:
                return t["task_id"]
        raise KeyError(handle)

    def _plan_id(self, messages: list[dict]) -> str | None:
        for m in messages:
            if m.get("name") == "commit_plan":
                return json.loads(m["content"])["plan_id"]
        return None
