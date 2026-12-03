"""Teacher-demonstration episodes, verification replay, job runner and SFT export.

Host-side mirror of ``projects.eeg.environment.native`` (which needs torch): the tool
dispatch executes ``SpectralEpisode`` methods with the same message/budget semantics
the image environment applies, minus Halo internals the export contract captures
verbatim instead.
"""

import json
import os
import time
from collections import Counter
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import (
    Grade,
    PublicCase,
    VerifierSpec,
)
from projects.eeg.contracts.spectral_tools import SUBMISSION_TEXT_NUDGE, SpectralContractVersion
from projects.eeg.environment.episode import SpectralEpisode

from .teacher import CachedTeacher, TeacherClient, TeacherError, TeacherRequest, TransientTeacherError

_ID_KEYS = {"qc_id", "plan_id", "receipt_id"}
_BUDGET_MESSAGE = "Error: Episode closed or tool budget spent."


def _canonical(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


class EpisodeContract(BaseModel):
    """Everything the hosted episode needs, captured verbatim from the live environment."""

    model_config = ConfigDict(extra="forbid")

    system_prompt: str
    tools: list[dict]
    user_template: str
    tool_limit: int = 8
    max_turns: int = 10
    max_generated_tokens: int = 4096
    family: str = "alpha_compare"
    contract_version: SpectralContractVersion = Field(default="v0", exclude_if=lambda version: version == "v0")


def contract_sha256(contract: EpisodeContract) -> str:
    return sha256(_canonical(contract.model_dump()).encode()).hexdigest()


def _dispatch(episode: SpectralEpisode, name: str, args: dict) -> str:
    """Execute one tool call exactly as ``EEGEnvironment``'s registered handlers do."""
    if name == "inspect_recording":
        return json.dumps(episode.inspect_recording(args["recording_handle"]))
    if name == "summarize_qc":
        return json.dumps(
            episode.summarize_qc(args["recording_handle"], args["roi_profile"], args["apply_supplied_flags"])
        )
    if name == "commit_plan":
        return json.dumps(episode.commit_tool_plan(args["recording_handle"], args["qc_id"], args["plan"]))
    if name == "compute_spectrum":
        return json.dumps(episode.compute_spectrum(args["plan_id"]))
    if name == "submit_result":
        return json.dumps(episode.submit_result(args["submission"]))
    return f"Error: unknown tool {name}"


def run_teacher_episode(
    public_root: Path,
    case: PublicCase,
    contract: EpisodeContract,
    teacher: TeacherClient,
    request_template: dict,
    attempt: int,
) -> dict:
    """Drive one episode against a teacher; returns the trajectory record."""
    if case.family != "alpha_compare" or contract.family != "alpha_compare":
        raise ValueError(f"teacher episodes only support alpha_compare, got {case.family!r}")
    public_root = Path(public_root)
    episode = SpectralEpisode(public_root, case, contract_version=contract.contract_version)
    messages: list[dict] = [
        {"role": "system", "content": contract.system_prompt},
        {
            "role": "user",
            "content": contract.user_template.format(goal=case.goal, recording_handle=case.recording_handle),
        },
    ]
    request_keys: list[str] = []
    spent = 0  # tool-call attempts, counted per call in the turn like native.py
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    turn_usage: list[dict] = []
    termination = "max_turns"
    truncated = False
    nudged = False
    teacher_tools = request_template.get("teacher_tools", contract.tools)
    teacher_provenance = {"provider": request_template["provider"], "model": request_template["model"]}
    if "teacher_tools" in request_template:
        teacher_provenance["tool_schema_sha256"] = sha256(_canonical(teacher_tools).encode()).hexdigest()
    for _turn in range(contract.max_turns):
        request = TeacherRequest(
            provider=request_template["provider"],
            model=request_template["model"],
            messages=[dict(m) for m in messages],
            tools=teacher_tools,
            temperature=float(request_template.get("temperature", 0.0)),
            top_p=float(request_template.get("top_p", 1.0)),
            max_tokens=int(request_template.get("max_tokens", contract.max_generated_tokens)),
            seed=attempt,
        )
        turn = teacher.complete(request)
        request_keys.append(request.request_key()[0])
        usage["prompt_tokens"] += turn.prompt_tokens
        usage["completion_tokens"] += turn.completion_tokens
        turn_usage.append({"prompt_tokens": turn.prompt_tokens, "completion_tokens": turn.completion_tokens})
        assistant = {
            "role": "assistant",
            "content": turn.content,
            "tool_calls": [tc.model_dump() for tc in turn.tool_calls],
        }
        messages.append(assistant)
        if usage["completion_tokens"] > contract.max_generated_tokens:
            termination = "token_limit"
            truncated = True
            break
        if not turn.tool_calls:
            # v3/v4 mirror of native._finalize_text_response: the first text-only
            # turn gets one user nudge when a submission is unrecorded and turns
            # remain; a second text-only turn ends the episode.
            if contract.contract_version in {"v3", "v4"} and not nudged and _turn < contract.max_turns - 1:
                nudged = True
                messages.append({"role": "user", "content": SUBMISSION_TEXT_NUDGE})
                continue
            termination = "text"
            break
        turn_calls = turn.tool_calls[: contract.tool_limit]
        spent += len(turn_calls)
        for offset, call in enumerate(turn_calls):
            name = call.function.name
            if spent - len(turn_calls) + offset >= contract.tool_limit or episode.submission is not None:
                content = _BUDGET_MESSAGE
            elif name not in _TOOL_NAMES:
                content = f"Error: unknown tool {name}"
            else:
                try:
                    args = json.loads(call.function.arguments)
                    if not isinstance(args, dict):
                        raise ValueError("tool arguments must be a JSON object")
                    content = _dispatch(episode, name, args)
                except Exception as exc:  # noqa: BLE001 - a tool fault is an observation
                    content = f"Error: {exc}"
            messages.append({"role": "tool", "content": content, "tool_call_id": call.id, "name": name})
        if episode.submission is not None:
            termination = "submitted"
            break
        if spent >= contract.tool_limit:
            termination = "budget_exhausted"
            break
    return {
        "task_id": case.task_id,
        "input_digest": case.input_digest,
        "contract_sha256": contract_sha256(contract),
        "attempt": attempt,
        "request_keys": request_keys,
        "usage": usage,
        "turn_usage": turn_usage,
        "termination": termination,
        "truncated": truncated,
        "nudged": nudged,
        "tool_calls": spent,
        "teacher": teacher_provenance,
        "messages": messages,
    }


_TOOL_NAMES = {
    "inspect_recording",
    "summarize_qc",
    "commit_plan",
    "compute_spectrum",
    "submit_result",
}


def _align_ids(recorded: Any, replayed: Any, mapping: dict[str, str]) -> None:
    """Learn recorded-ID -> replayed-ID pairs at the receipt keys of a tool result."""
    if isinstance(recorded, dict) and isinstance(replayed, dict):
        for key, value in recorded.items():
            if key in _ID_KEYS and isinstance(value, str) and isinstance(replayed.get(key), str):
                mapping[value] = replayed[key]
            else:
                _align_ids(value, replayed.get(key), mapping)
    elif isinstance(recorded, list) and isinstance(replayed, list):
        for a, b in zip(recorded, replayed, strict=False):
            _align_ids(a, b, mapping)


def _fail(reason: str) -> Grade:
    return Grade(success=False, reward=0, reason=reason)


def verify_trajectory(
    case: PublicCase,
    verifier: VerifierSpec,
    trajectory_path: Path,
    public_root: Path,
    contract: EpisodeContract,
) -> Grade:
    """Re-verify a recorded trajectory: identity, structure, budgets, replay, then grading.

    The completion-token budget uses teacher-reported usage; the served tokenizer is
    the authority at SFT time (Halo drops overlong rows), so this check is conservative.
    """
    try:
        traj = json.loads(Path(trajectory_path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return _fail(f"unreadable:{exc}")
    if (
        traj.get("task_id") != case.task_id
        or traj.get("input_digest") != case.input_digest
        or traj.get("contract_sha256") != contract_sha256(contract)
    ):
        return _fail("identity_mismatch")
    messages = traj.get("messages") or []
    expected_user = contract.user_template.format(goal=case.goal, recording_handle=case.recording_handle)
    if (
        len(messages) < 2
        or messages[0].get("role") != "system"
        or messages[0].get("content") != contract.system_prompt
        or messages[1].get("role") != "user"
        or messages[1].get("content") != expected_user
    ):
        return _fail("identity_mismatch")
    assistant_msgs = [m for m in messages if m.get("role") == "assistant"]
    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    if traj.get("truncated") or traj.get("termination") == "token_limit":
        return _fail("truncated")
    if len(tool_msgs) > contract.tool_limit or len(assistant_msgs) > contract.max_turns:
        return _fail("budget_exceeded")
    # Completion tokens are teacher-reported usage; the served tokenizer is the
    # authority at SFT time (Halo drops overlong rows). The per-turn list is the
    # source of truth; fall back to the aggregate for older records.
    per_turn = traj.get("turn_usage")
    total_completion = (
        sum(int(u.get("completion_tokens", 0)) for u in per_turn)
        if per_turn is not None
        else int(traj.get("usage", {}).get("completion_tokens", 0))
    )
    if total_completion > contract.max_generated_tokens:
        return _fail("budget_exceeded")
    for m in tool_msgs:
        content = m.get("content") or ""
        if content.startswith("Error: unknown tool"):
            return _fail("unknown_tool")
        if content.startswith("Error:"):
            return _fail("tool_error")
    # Structural pairing: an assistant turn's N calls must be followed by exactly the
    # matching N tool messages, in order, by tool_call_id and name; nothing may follow
    # a recorded submission; a text-only assistant turn must be the last message.
    pairs: list[tuple[dict, dict]] = []
    seen_call_ids: set[str] = set()
    submitted = False
    nudged = False
    i = 2
    while i < len(messages):
        m = messages[i]
        if m.get("role") == "user":
            # Exactly one SUBMISSION_TEXT_NUDGE, only under v3/v4, only after a
            # text-only assistant turn and only if an assistant turn follows.
            if (
                contract.contract_version not in {"v3", "v4"}
                or nudged
                or submitted
                or m.get("content") != SUBMISSION_TEXT_NUDGE
                or messages[i - 1].get("role") != "assistant"
                or messages[i - 1].get("tool_calls")
                or i + 1 >= len(messages)
            ):
                return _fail("malformed_structure")
            nudged = True
            i += 1
            continue
        if submitted or m.get("role") != "assistant":
            return _fail("malformed_structure")
        calls = m.get("tool_calls") or []
        if not calls:
            if i != len(messages) - 1 and not (
                contract.contract_version in {"v3", "v4"}
                and not nudged
                and messages[i + 1].get("role") == "user"
                and messages[i + 1].get("content") == SUBMISSION_TEXT_NUDGE
            ):
                return _fail("malformed_structure")
            i += 1
            continue
        results = messages[i + 1 : i + 1 + len(calls)]
        if len(results) != len(calls) or any(r.get("role") != "tool" for r in results):
            return _fail("malformed_structure")
        for call, result in zip(calls, results, strict=True):
            call_id = call.get("id")
            if call_id in seen_call_ids:
                return _fail("malformed_structure")
            seen_call_ids.add(call_id)
            if result.get("tool_call_id") != call_id or result.get("name") != call.get("function", {}).get("name"):
                return _fail("malformed_structure")
            pairs.append((call, result))
            if call.get("function", {}).get("name") == "submit_result":
                try:
                    if json.loads(result.get("content") or "").get("recorded"):
                        submitted = True
                except json.JSONDecodeError:
                    return _fail("malformed_structure")
        i += 1 + len(calls)
    if not submitted:
        return _fail("no_submission")

    episode = SpectralEpisode(Path(public_root), case, contract_version=contract.contract_version)
    id_map: dict[str, str] = {}
    for step, (call, tool_msg) in enumerate(pairs, start=1):
        recorded = tool_msg.get("content") or ""
        name = call.get("function", {}).get("name", "")
        if name not in _TOOL_NAMES:
            return _fail("unknown_tool")
        try:
            args = json.loads(call["function"]["arguments"])
            for old, new in id_map.items():
                args = json.loads(json.dumps(args).replace(old, new))
            replayed = _dispatch(episode, name, args)
        except Exception as exc:  # noqa: BLE001
            return _fail(f"replay_mismatch:{step}:{exc}")
        try:
            _align_ids(json.loads(recorded), json.loads(replayed), id_map)
        except json.JSONDecodeError:
            return _fail(f"replay_mismatch:{step}")
        comparable = replayed
        for old, new in id_map.items():
            comparable = comparable.replace(new, old)
        if comparable != recorded:
            return _fail(f"replay_mismatch:{step}")
    if episode.submission is None:
        return _fail("no_submission")
    return episode.grade(verifier)


def _manifest_sha(collection_root: Path) -> str:
    return sha256((Path(collection_root) / "private" / "manifest.json").read_bytes()).hexdigest()


def _load_manifest(collection_root: Path) -> dict:
    return json.loads((Path(collection_root) / "private" / "manifest.json").read_text())


def _split_guard(
    collection_root: Path,
    task_id: str,
    manifest: dict,
    allow_development: bool,
) -> dict:
    """Return the task's manifest row; raises for disallowed splits/families."""
    prov_path = Path(collection_root) / "private" / "provenance" / f"{task_id}.json"
    if not prov_path.exists():
        raise ValueError(f"no provenance for task {task_id}")
    prov = json.loads(prov_path.read_text())
    split = prov["case_spec"]["split"]
    if split == "blind_test":
        raise ValueError(f"task {task_id} is blind_test: never demonstrated")
    if split == "development" and not allow_development:
        raise ValueError(f"task {task_id} is development: pass allow_development to export")
    rows = {t["task_id"]: t for t in manifest["tasks"]}
    row = rows.get(task_id)
    if row is None:
        raise ValueError(f"task {task_id} is not in the collection manifest")
    # The config's train list is authoritative: a task-level family outside it is
    # held-out even if some other train row happened to use it.
    train_families = set(manifest.get("goal_families", {}).get("train") or [])
    if not train_families:
        train_families = {t["goal_family"] for t in manifest["tasks"] if t["split"] == "train"}
    if row["goal_family"] not in train_families:
        raise ValueError(f"task {task_id} uses held-out goal family {row['goal_family']!r}: refused")
    return row


class DemonstrationPolicy(Protocol):
    """Additional eligibility and early-stop rules for a particular batch."""

    name: str

    def rejection(self, case: PublicCase, trajectory: dict) -> str | None: ...

    def stop_reason(self, possible_task_ids: set[str]) -> str | None: ...


def generate_demonstrations(
    job_dir: Path,
    collection_root: Path,
    contract: EpisodeContract,
    teacher: TeacherClient,
    request_template: dict,
    task_ids: list[str],
    max_attempts: int,
    transient_retries: int = 3,
    allow_development: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    *,
    policy: DemonstrationPolicy | None = None,
) -> dict:
    """Run teacher episodes until each task is eligible, attempts run out, or the policy stops."""
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "trajectories").mkdir(exist_ok=True)
    manifest = _load_manifest(collection_root)
    run_key = sha256(
        _canonical(
            {
                "contract": contract_sha256(contract),
                "manifest": _manifest_sha(collection_root),
                "request_template": request_template,
                "generator_version": manifest["generator_version"],
                "task_ids": task_ids if policy is not None else sorted(task_ids),
                "max_attempts": max_attempts,
                **({"policy": policy.name} if policy is not None else {}),
            }
        ).encode()
    ).hexdigest()
    job_path = job_dir / "job.json"
    if job_path.exists():
        stored = json.loads(job_path.read_text())
        if stored["run_key"] != run_key:
            raise ValueError(f"job_dir run_key differs: {stored['run_key']} != {run_key}")
    else:
        tmp = job_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"run_key": run_key}, indent=2) + "\n")
        os.replace(tmp, job_path)

    ledger_path = job_dir / "ledger.jsonl"
    finished: dict[str, dict] = {}
    attempts_done = Counter()
    if ledger_path.exists():
        for line in ledger_path.read_text().splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            attempts_done[entry["task_id"]] += 1
            if entry["grade_success"] and not entry.get("policy_rejection"):
                finished[entry["task_id"]] = entry
    rows = {t["task_id"]: t for t in manifest["tasks"]}
    teacher = CachedTeacher(teacher, job_dir / "cache")
    public_root = Path(collection_root) / "public"
    summary_tasks = []
    pending = {task_id for task_id in task_ids if task_id not in finished and attempts_done[task_id] < max_attempts}
    stop_reason = None
    with ledger_path.open("a") as ledger:
        for task_id in task_ids:
            _split_guard(collection_root, task_id, manifest, allow_development)
            if task_id in finished:
                summary_tasks.append({"task_id": task_id, "status": "accepted", "skipped": True})
                continue
            start = attempts_done.get(task_id, 0)
            if start >= max_attempts:
                summary_tasks.append({"task_id": task_id, "status": "exhausted", "skipped": True})
                continue
            if policy is not None and (stop_reason := policy.stop_reason(finished.keys() | pending)):
                break
            case = load_public_case(public_root, task_id)
            verifier = VerifierSpec.model_validate_json(
                (Path(collection_root) / "trusted" / "verifier" / f"{task_id}.json").read_text()
            )
            accepted = False
            failed_reason = None
            for attempt in range(start, max_attempts):
                for retry in range(transient_retries + 1):
                    try:
                        traj = run_teacher_episode(public_root, case, contract, teacher, request_template, attempt)
                        break
                    except TransientTeacherError:
                        if retry == transient_retries:
                            raise
                        sleep(2.0**retry)
                    except TeacherError as exc:
                        if policy is not None:
                            raise
                        failed_reason = f"teacher_error:{exc}"
                        traj = None
                        break
                if traj is None:
                    break
                traj_dir = job_dir / "trajectories" / task_id
                traj_dir.mkdir(parents=True, exist_ok=True)
                traj_path = traj_dir / f"a{attempt}.json"
                tmp = traj_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(traj, indent=2, sort_keys=True) + "\n")
                os.replace(tmp, traj_path)
                grade = verify_trajectory(case, verifier, traj_path, public_root, contract)
                rejection = policy.rejection(case, traj) if grade.success and policy is not None else None
                entry = {
                    "task_id": task_id,
                    "attempt": attempt,
                    "termination": traj["termination"],
                    "nudged": traj.get("nudged", False),
                    "grade_success": grade.success,
                    "grade_reason": grade.reason,
                    "trajectory_sha256": sha256(traj_path.read_bytes()).hexdigest(),
                    "requests": len(traj["request_keys"]),
                    "tokens": traj["usage"],
                    "cache": dict(teacher.stats),
                }
                if rejection:
                    entry["policy_rejection"] = rejection
                ledger.write(json.dumps(entry, sort_keys=True) + "\n")
                ledger.flush()
                if grade.success and rejection is None:
                    finished[task_id] = entry
                    accepted = True
                    break
            pending.discard(task_id)
            if accepted:
                summary_tasks.append({"task_id": task_id, "status": "accepted"})
            else:
                summary_tasks.append({"task_id": task_id, "status": "failed", "reason": failed_reason})
    ledger_rows = (
        [json.loads(line) for line in ledger_path.read_text().splitlines() if line.strip()]
        if ledger_path.exists()
        else []
    )
    summary = {
        "run_key": run_key,
        "tasks": summary_tasks,
        "accepted": sorted(finished),
        "rejected_by_reason": dict(Counter(e["grade_reason"] for e in ledger_rows if not e["grade_success"])),
        "per_split": dict(Counter(rows[t["task_id"]]["split"] for t in summary_tasks if t["task_id"] in rows)),
        "requests": sum(e.get("requests", 0) for e in ledger_rows),
        "cache": dict(teacher.stats),
        "tokens": {
            "prompt": sum(e["tokens"]["prompt_tokens"] for e in ledger_rows),
            "completion": sum(e["tokens"]["completion_tokens"] for e in ledger_rows),
        },
        "attempts": len(ledger_rows),
    }
    if policy is not None:
        summary["stop_reason"] = stop_reason
        summary["unattempted"] = sorted(set(task_ids) - {entry["task_id"] for entry in ledger_rows})
        summary["accepted_trajectories"] = {
            task_id: {key: entry[key] for key in ("attempt", "trajectory_sha256")}
            for task_id, entry in finished.items()
        }
        summary["replay_accepted"] = sorted({entry["task_id"] for entry in ledger_rows if entry["grade_success"]})
        summary["policy_rejections"] = [
            {"task_id": entry["task_id"], "attempt": entry["attempt"], "reason": entry["policy_rejection"]}
            for entry in ledger_rows
            if "policy_rejection" in entry
        ]
    (job_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def trajectory_was_nudged(trajectory: dict) -> bool:
    return trajectory.get("nudged", False) or any(
        message.get("role") == "user" and message.get("content") == SUBMISSION_TEXT_NUDGE
        for message in trajectory.get("messages") or []
    )


def export_sft_rows(
    verified_paths: list[Path],
    output: Path,
    collection_root: Path,
    contract: EpisodeContract,
    include_nudged: bool = False,
    mix_path: Path | None = None,
) -> dict[str, int]:
    """Re-verify trajectories from bytes and export OpenAI-shaped SFT rows.

    Trajectories that needed the v3/v4 submission text nudge are excluded by
    default (rejection reason ``nudged``); pass ``include_nudged`` to keep them.

    With ``mix_path``, trajectories for tasks outside the mix are refused and
    rows are routed by the mix's ``sft_split``: ``sft_train`` to ``train.jsonl``,
    ``sft_validation`` to ``test.jsonl``.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    mix_splits: dict[str, str] | None = None
    mix: dict | None = None
    if mix_path is not None:
        mix = json.loads(Path(mix_path).read_text())
        mix_splits = {t["task_id"]: t["sft_split"] for t in mix["tasks"]}
    manifest = _load_manifest(collection_root)
    public_root = Path(collection_root) / "public"
    rows_by_task = {t["task_id"]: t for t in manifest["tasks"]}
    train_families = set(manifest.get("goal_families", {}).get("train") or [])
    if not train_families:
        train_families = {t["goal_family"] for t in manifest["tasks"] if t["split"] == "train"}
    splits_seen: dict[str, str] = {}
    accepted: dict[str, list[dict]] = {"train": [], "development": []}
    rejected = Counter()
    provenance_rows = []
    for path in verified_paths:
        path = Path(path)
        try:
            traj = json.loads(path.read_text())
            task_id = traj["task_id"]
        except (OSError, json.JSONDecodeError, KeyError) as exc:
            rejected[f"unreadable:{type(exc).__name__}"] += 1
            continue
        row = rows_by_task.get(task_id)
        if row is None:
            rejected["not_in_manifest"] += 1
            continue
        split = row["split"]
        if split == "blind_test":
            rejected["blind_test"] += 1
            continue
        if row["goal_family"] not in train_families:
            rejected["held_out_family"] += 1
            continue
        if mix_splits is not None and task_id not in mix_splits:
            rejected["not_in_mix"] += 1
            continue
        lineage = row["lineage_id"]
        if lineage in splits_seen and splits_seen[lineage] != split:
            rejected["lineage_in_both_splits"] += 1
            continue
        case = load_public_case(public_root, task_id)
        verifier = VerifierSpec.model_validate_json(
            (Path(collection_root) / "trusted" / "verifier" / f"{task_id}.json").read_text()
        )
        grade = verify_trajectory(case, verifier, path, public_root, contract)
        if not grade.success:
            rejected[f"verify:{grade.reason}"] += 1
            continue
        if not include_nudged and trajectory_was_nudged(traj):
            rejected["nudged"] += 1
            continue
        if any(p["task_id"] == task_id for p in provenance_rows):
            rejected["duplicate_task"] += 1
            continue
        if mix_splits is not None:
            bucket = "train" if mix_splits[task_id] == "sft_train" else "development"
        else:
            bucket = split
        splits_seen[lineage] = split
        accepted[bucket].append({"messages": traj["messages"], "tools": contract.tools})
        provenance_rows.append(
            {
                "task_id": task_id,
                "lineage_id": lineage,
                "split": split,
                "goal_family": row["goal_family"],
                "trajectory_sha256": sha256(path.read_bytes()).hexdigest(),
                "teacher": traj.get("teacher"),
            }
        )
    counts: dict[str, int] = {}
    manifest_out = {"rows": {}, "rejected": dict(rejected), "provenance": provenance_rows}
    for split, rows in accepted.items():
        name = "train" if split == "train" else "test"
        path = output / f"{name}.jsonl"
        with path.open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
        counts[name] = len(rows)
        manifest_out["rows"][name] = {"count": len(rows), "sha256": sha256(path.read_bytes()).hexdigest()}
    manifest_out["contract_sha256"] = contract_sha256(contract)
    manifest_out["collection_manifest_sha256"] = _manifest_sha(collection_root)
    if mix is not None:
        manifest_out["mix_sha256"] = mix["mix_sha256"]
        manifest_out["sft_split_counts"] = {
            "sft_train": len(accepted["train"]),
            "sft_validation": len(accepted["development"]),
        }
        manifest_out["sft_split_coverage"] = mix["sft_split_coverage"]
    (output / "manifest.json").write_text(json.dumps(manifest_out, indent=2, sort_keys=True) + "\n")
    return counts
