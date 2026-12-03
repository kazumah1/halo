"""Prompted-base run for the headroom gate: any OpenAI-compatible server driving SpectralEpisode with native tools.

Mirrors EEGEnvironment per contract version: the shared prompt, tool schemas and opening message, the nudges, and
the budgets (8 tool attempts, 10 turns, 1024 tokens per turn, 4096 per episode). EEGEnvironment itself imports halo,
which needs torch. A served bf16 model (vLLM) is the gate's run; a quantized local one (Ollama /v1) only a proxy.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import get_args

from pydantic import ValidationError

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import AnalysisPlan, PublicCase, VerifierSpec
from projects.eeg.contracts.spectral_tools import (
    EVAL_TURN_TOKEN_LIMIT,
    SPECTRAL_TOOLS,
    SUBMISSION_TEXT_NUDGE,
    SYSTEM_PROMPTS,
    TOKEN_LIMIT,
    TOOL_LIMIT,
    TURN_LIMIT,
    USER_TEMPLATE,
    SpectralContractVersion,
    parse_tool_plan,
)
from projects.eeg.environment.episode import SpectralEpisode

# Copies of NativeToolUseEnvironment's no-reasoning nudges; test_reference_local_base checks them where halo imports.
EMPTY_TURN_NUDGE = (
    "Your previous turn ended without a tool call or an answer, so nothing was recorded. Make your tool call "
    "now, or give your final answer, with the best solution you have."
)
LENGTH_CUTOFF_NUDGE = (
    "Your previous turn was cut off before you made a tool call, so nothing was recorded. Make "
    "your tool call now with the best solution you have."
)
BUDGET_SPENT = "Error: Episode closed or tool budget spent."
TOOLS = {
    version: [tool.openai_schema(version) for tool in SPECTRAL_TOOLS] for version in get_args(SpectralContractVersion)
}
PLAN_FIELD_CATEGORY = {
    "roi_profile": "wrong_roi",
    "minimum_count": "wrong_minimum",
    "contrast": "wrong_order",
    "condition_map": "wrong_mapping",
    "apply_supplied_flags": "wrong_flags",
    "protocol_id": "wrong_protocol",
}

# (messages, tools) -> {"message": assistant message, "finish_reason": str, "completion_tokens": int}
Chat = Callable[[list[dict], list[dict]], dict]


def opening_messages(case: PublicCase, contract_version: SpectralContractVersion) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPTS[contract_version]},
        {"role": "user", "content": USER_TEMPLATE.format(goal=case.goal, recording_handle=case.recording_handle)},
    ]


def _call_tool(episode: SpectralEpisode, name: str, args: dict) -> str:
    handlers = {
        "inspect_recording": lambda a: episode.inspect_recording(a["recording_handle"]),
        "summarize_qc": lambda a: episode.summarize_qc(
            a["recording_handle"], a["roi_profile"], a["apply_supplied_flags"]
        ),
        "commit_plan": lambda a: episode.commit_tool_plan(a["recording_handle"], a["qc_id"], a["plan"]),
        "compute_spectrum": lambda a: episode.compute_spectrum(a["plan_id"]),
        "submit_result": lambda a: episode.submit_result(a["submission"]),
    }
    if name not in handlers:
        return f"Error: unknown tool {name}"
    try:
        return json.dumps(handlers[name](args))
    except (KeyError, TypeError, ValueError, ValidationError) as error:
        return f"Error: {type(error).__name__}: {error}"


def _arguments(call: dict) -> dict | None:
    """A tool call's arguments as a dict, or None when they are not a JSON object."""
    arguments = call["function"]["arguments"]
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    return arguments if isinstance(arguments, dict) else None


def build_chat(server: dict) -> Chat:
    """A Chat over the server's /chat/completions; raises when the reply carries no completion token count."""

    def chat(messages: list[dict], tools: list[dict]) -> dict:
        body = {
            "model": server["model"],
            "messages": messages,
            "tools": tools,
            "temperature": server["temperature"],
            "max_tokens": EVAL_TURN_TOKEN_LIMIT,
        }
        headers = {"Content-Type": "application/json"}
        if server["api_key"]:
            headers["Authorization"] = f"Bearer {server['api_key']}"
        request = urllib.request.Request(f"{server['base_url']}/chat/completions", json.dumps(body).encode(), headers)
        with urllib.request.urlopen(request, timeout=600) as response:
            reply = json.loads(response.read())
        completion_tokens = (reply.get("usage") or {}).get("completion_tokens")
        if not isinstance(completion_tokens, int):
            raise ValueError("server reply has no usage.completion_tokens, so the episode token budget cannot be kept")
        choice = reply["choices"][0]
        message = choice["message"]
        return {
            "message": {
                key: message[key] for key in ("role", "content", "tool_calls") if message.get(key) is not None
            },
            "finish_reason": choice.get("finish_reason"),
            "completion_tokens": completion_tokens,
        }

    return chat


def run_episode(
    chat: Chat,
    public_root: Path,
    task_id: str,
    verifier: VerifierSpec,
    contract_version: SpectralContractVersion,
) -> dict:
    """One graded episode under EEGEnvironment's budgets; the transcript is returned for failure analysis.

    A turn starts only while a full EVAL_TURN_TOKEN_LIMIT turn fits in what is left of TOKEN_LIMIT, as Halo's
    episode effort reserves it. Every call in a turn counts as an attempt; at most TOOL_LIMIT of them run.
    """
    case = load_public_case(public_root, task_id)
    episode = SpectralEpisode(public_root, case, contract_version=contract_version)
    messages = opening_messages(case, contract_version)
    attempts, generated, stop = 0, 0, "turn_limit"
    submission_nudged = False
    for turn_index in range(TURN_LIMIT):
        if TOKEN_LIMIT - generated < EVAL_TURN_TOKEN_LIMIT:
            stop = "token_limit"
            break
        turn = chat(messages, TOOLS[contract_version])
        generated += turn["completion_tokens"]
        reply = turn["message"]
        messages.append(reply)
        tool_calls = reply.get("tool_calls") or []
        if not tool_calls:
            if turn["finish_reason"] == "length":
                messages.append({"role": "user", "content": LENGTH_CUTOFF_NUDGE})
                continue
            if not (reply.get("content") or "").strip():
                messages.append({"role": "user", "content": EMPTY_TURN_NUDGE})
                continue
            if contract_version in {"v3", "v4"} and not submission_nudged and turn_index + 1 < TURN_LIMIT:
                submission_nudged = True
                messages.append({"role": "user", "content": SUBMISSION_TEXT_NUDGE})
                continue
            stop = "no_tool_call"
            break
        for offset, call in enumerate(tool_calls[:TOOL_LIMIT]):
            arguments = _arguments(call)
            if attempts + offset >= TOOL_LIMIT or episode.submission is not None:
                content = BUDGET_SPENT
            elif arguments is None:
                content = "Error: tool arguments are not a JSON object."
            else:
                content = _call_tool(episode, call["function"]["name"], arguments)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
        attempts += len(tool_calls)
        if episode.submission is not None:
            stop = "submitted"
            break
        if attempts >= TOOL_LIMIT:
            stop = "tool_limit"
            break
    grade = episode.grade(verifier)
    return {
        "task_id": task_id,
        "success": grade.success,
        "reason": grade.reason,
        "stop": stop,
        "tool_calls": attempts,
        "completion_tokens": generated,
        "messages": messages,
    }


def _field_category(
    name: str,
    category: str,
    attempted: AnalysisPlan,
    required: AnalysisPlan,
    has_flags: bool,
    contract_version: SpectralContractVersion,
) -> str | None:
    if name == "apply_supplied_flags" and not has_flags:
        return "moot_flags" if contract_version == "v0" else None
    if name == "contrast" and set(attempted.contrast) != set(required.contrast):
        return "contrast_not_labels"
    return category


def classify_failure(
    result: dict, required: AnalysisPlan, has_flags: bool, contract_version: SpectralContractVersion
) -> list[str]:
    """Evaluation-design §5 categories for one graded episode; empty when it succeeded.

    Plan categories come from the first plan the model tried to commit, so a later retry does not hide them.
    A flag choice on a recording with no supplied flags changes nothing: v0 grades it wrong (moot_flags, a grader
    fault) and v1 on accept it, so it is no category there. A contrast naming anything but the two condition labels
    is contrast_not_labels, not an order error.
    """
    if result["success"]:
        return []
    calls = [call for m in result["messages"] for call in m.get("tool_calls") or []]
    names = [call["function"]["name"] for call in calls]
    plans = [(_arguments(call) or {}).get("plan") for call in calls if call["function"]["name"] == "commit_plan"]
    if plans:
        try:
            attempted = parse_tool_plan(plans[0], contract_version)
        except ValueError:
            return ["malformed_call"]
        wrong = [
            _field_category(name, category, attempted, required, has_flags, contract_version)
            for name, category in PLAN_FIELD_CATEGORY.items()
            if getattr(attempted, name) != getattr(required, name)
        ]
        wrong = [category for category in wrong if category is not None]
        if wrong:
            return wrong
    if "submit_result" not in names:
        unparsed = any(
            "<tool_call>" in (m.get("content") or "") for m in result["messages"] if m["role"] == "assistant"
        )
        return ["malformed_call" if unparsed else "no_submission"]
    return [f"grade:{result['reason']}"]


def evaluate(chat: Chat, public_root: Path, dataset: Path, contract_version: SpectralContractVersion) -> dict:
    results = []
    for line in dataset.read_text().splitlines():
        row = json.loads(line)
        verifier = VerifierSpec.model_validate_json(row["verifier_spec"])
        result = run_episode(chat, public_root, row["task_id"], verifier, contract_version)
        case = load_public_case(public_root, row["task_id"])
        has_flags = bool(case.bad_channels or case.bad_spans)
        result["categories"] = classify_failure(result, verifier.required_plan, has_flags, contract_version)
        results.append(result)
    return {
        "contract_version": contract_version,
        "cases": len(results),
        "solved": sum(r["success"] for r in results),
        "completion_tokens": sum(r["completion_tokens"] for r in results),
        "reasons": dict(Counter(r["reason"] for r in results)),
        "stops": dict(Counter(r["stop"] for r in results)),
        "categories": dict(Counter(c for r in results for c in r["categories"])),
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible root, e.g. http://localhost:11434/v1")
    parser.add_argument("--api-key-env", help="Environment variable holding the server's bearer token.")
    parser.add_argument("--contract-version", required=True, choices=get_args(SpectralContractVersion))
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature; match the served run.")
    parser.add_argument("--public-root", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    server = {
        "model": args.model,
        "base_url": args.base_url.rstrip("/"),
        "api_key": os.environ[args.api_key_env] if args.api_key_env else None,
        "temperature": args.temperature,
    }
    report = evaluate(build_chat(server), args.public_root, args.dataset, args.contract_version)
    report.update(model=args.model, base_url=server["base_url"], temperature=args.temperature)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
