"""Independent audit of served native spectral trajectories: per-episode plan, recovery and submission events.

Expectations come from each goal's own wording and the frozen verifier's required plan; the tool outputs in the
transcript are the only environment state read. Each failed episode gets one primary cause, keyed by whether its
contract put the needed fact where the model acted (training candidate) or left it out (instructions can fix it).
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from projects.eeg.contracts.records import AnalysisPlan, VerifierSpec
from projects.eeg.evaluation.minimum_pairs_audit import DEFAULT_MINIMUM, SECONDS_PER_WINDOW

ERROR_PREFIX = "Error"
NUMBER_WORDS = {"ten": 10, "twenty": 20, "forty": 40}
_NUMBER = r"(\d+|" + "|".join(NUMBER_WORDS) + r")"
SECONDS_CLAUSE = re.compile(rf"\b{_NUMBER}(?: clean)? (?:seconds|s)\b")
WINDOWS_CLAUSE = re.compile(rf"\b{_NUMBER} clean (?:(?:2-second |two-second )?windows|2-s win)\b")
# Post-run audit only. These goals put "clean" after the duration.
WINDOWS_OF_CLEAN = re.compile(r"\b(10|20) two-second windows of clean (?:data|EEG)\b")
DEFAULT_CLAUSE = re.compile(r"\bdefault minimum\b")
# A reply that names the allowed minimum_count values, or minimum_count itself, in seconds.
COUNT_READ_AS_SECONDS = re.compile(
    r"\b(?:10|20|ten|twenty) (?:or|and) (?:10|20|ten|twenty) (?:clean )?seconds\b|minimum_count.{0,60}\bseconds\b"
)
# Plan refusals about the minimum: v2 and v3 name minimum_count; v4 names the requested minimum and odd seconds.
MINIMUM_REFUSALS = ("minimum_count must be", "requested minimum must resolve", "must be a multiple of two")
LITERAL_UNITS = ("seconds", "windows")
LITERAL_READINGS = ("as_stated", "same_windows", "unit_swapped", "amount_changed", "other")
ERROR_HEAD = re.compile(r"^Error:\s*(?:\w+Error:\s*)?")
FIELDS_TO_FIX = re.compile(r"Fix (.+?) in submit_result")
OMITTED_REASON = "fields:abstention_reason"
SUBMISSION_KEYS = {"task_id", "status"}
UNIT_ERRORS = ("seconds_as_windows", "seconds_multiplied", "windows_as_seconds")
CAUSES = (
    "minimum_unit_silently_accepted",
    "minimum_refused_then_abandoned",
    "minimum_refused_then_wrong_recommit",
    "submission_written_as_text",
    "abstention_not_submitted",
    "abstention_reason_omitted",
    "invented_receipt",
    "plan_field_wrong",
    "copied_values_altered",
    "condition_labels_reordered",
    "repeated_after_explicit_error",
    "other",
)
# Per contract, the causes whose needed fact was absent where the model acted, so instructions or tool feedback can
# supply it. v2 gives minimum_count no unit and its refusal none, never names submit_result, ends the episode on a text
# reply and gives no receipt guidance. v3 adds each of those, so under v3 every cause had its fact in front of the model.
ADDRESSABLE_CAUSES = {
    "v2": frozenset(
        {
            "minimum_unit_silently_accepted",
            "minimum_refused_then_abandoned",
            "minimum_refused_then_wrong_recommit",
            "submission_written_as_text",
            "abstention_not_submitted",
            "abstention_reason_omitted",
            "invented_receipt",
        }
    ),
    "v3": frozenset(),
    "v4": frozenset(),
}


def _tool_calls(messages: list[dict]) -> list[tuple[dict, str | None]]:
    """Each assistant tool call with the content of the tool message answering it (None when none answered)."""
    replies = {m.get("tool_call_id"): m["content"] for m in messages if m["role"] == "tool"}
    return [
        (call, replies.get(call["id"]))
        for m in messages
        if m["role"] == "assistant"
        for call in m.get("tool_calls") or []
    ]


def _arguments(call: dict) -> dict | None:
    arguments = call["function"]["arguments"]
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    return arguments if isinstance(arguments, dict) else None


def _refused(reply: str | None) -> bool:
    return reply is None or reply.startswith(ERROR_PREFIX)


def _names_minimum(reply: str | None) -> bool:
    return reply is not None and any(marker in reply for marker in MINIMUM_REFUSALS)


def _reported_window_counts(plan_calls: list, literals: list) -> list[tuple[int | None, int | None]]:
    """(reference windows, tool-reported minimum_count) for each accepted v4 commit with a literal."""
    pairs = []
    for (_, reply), literal in zip(plan_calls, literals, strict=True):
        if literal is None or _refused(reply):
            continue
        reported = json.loads(reply).get("minimum_count")
        pairs.append((literal_window_count(*literal), reported))
    return pairs


def literal_minimum(plan: object) -> tuple[int, str] | None:
    """The v4 plan's literal (amount, unit) as written, or None when it is missing or malformed."""
    minimum = plan.get("minimum") if isinstance(plan, dict) else None
    if not isinstance(minimum, dict) or set(minimum) != {"amount", "unit"}:
        return None
    amount, unit = minimum["amount"], minimum["unit"]
    if type(amount) is not int or amount <= 0 or unit not in LITERAL_UNITS:
        return None
    return amount, unit


def literal_window_count(amount: int, unit: str) -> int | None:
    """Clean two-second windows a literal asks for; None for an odd number of seconds."""
    if unit == "windows":
        return amount
    windows, remainder = divmod(amount, SECONDS_PER_WINDOW)
    return None if remainder else windows


def _plan(arguments: dict | None, contract_version: str) -> AnalysisPlan | None:
    plan = (arguments or {}).get("plan")
    if contract_version == "v4":
        literal = literal_minimum(plan)
        windows = None if literal is None else literal_window_count(*literal)
        if windows is None:
            return None
        plan = {key: value for key, value in plan.items() if key != "minimum"} | {"minimum_count": windows}
    try:
        return AnalysisPlan.model_validate(plan)
    except ValidationError:
        return None


def stated_minimum(goal: str) -> tuple[str, int, int]:
    """(wording, stated number, clean windows) for the goal's minimum clause; raises unless exactly one is stated."""
    found = [
        (unit, NUMBER_WORDS.get(match) or int(match))
        for unit, pattern in (("seconds", SECONDS_CLAUSE), ("windows", WINDOWS_CLAUSE), ("windows", WINDOWS_OF_CLEAN))
        for match in pattern.findall(goal)
    ]
    if DEFAULT_CLAUSE.search(goal) and not found:
        return "default", DEFAULT_MINIMUM, DEFAULT_MINIMUM
    if len(found) != 1:
        raise ValueError(f"goal states no single minimum: {goal!r}")
    unit, number = found[0]
    if unit == "windows":
        return unit, number, number
    if number % SECONDS_PER_WINDOW:
        raise ValueError(f"{number} clean seconds is not a whole number of windows")
    return unit, number, number // SECONDS_PER_WINDOW


def literal_reading(goal: str, literal: tuple[int, str]) -> str:
    """How a v4 literal relates to the goal: copied as stated, a different literal for the same windows, the stated
    amount under the other unit, the stated unit with another amount, or other."""
    wording, stated, windows = stated_minimum(goal)
    amount, unit = literal
    if wording != "default" and literal == (stated, wording):
        return "as_stated"
    if literal_window_count(amount, unit) == windows:
        return "same_windows"
    if wording != "default" and amount == stated:
        return "unit_swapped"
    if wording != "default" and unit == wording:
        return "amount_changed"
    return "other"


def minimum_error(goal: str, observed: int) -> str | None:
    """How a minimum_count departs from the goal's request: None when it matches."""
    wording, stated, windows = stated_minimum(goal)
    if observed == windows:
        return None
    if wording == "seconds" and observed == stated:
        return "seconds_as_windows"
    if wording == "seconds" and observed == stated * SECONDS_PER_WINDOW:
        return "seconds_multiplied"
    if wording == "windows" and observed == stated * SECONDS_PER_WINDOW:
        return "windows_as_seconds"
    return "other_minimum"


def _flags_supplied(calls: list[tuple[dict, str | None]]) -> bool:
    """Whether inspect_recording showed supplied quality flags; True when the transcript never read the metadata."""
    for call, reply in calls:
        if call["function"]["name"] == "inspect_recording" and not _refused(reply):
            case = json.loads(reply)
            return bool(case.get("bad_channels") or case.get("bad_spans"))
    return True


def _wrong_fields(plan: AnalysisPlan, required: AnalysisPlan, flags_supplied: bool) -> list[str]:
    """Fields that differ as the v2 grader reads them: a flag choice is moot on a recording without supplied flags."""
    ignored = set() if flags_supplied else {"apply_supplied_flags"}
    return [
        name
        for name in AnalysisPlan.model_fields
        if name not in ignored and getattr(plan, name) != getattr(required, name)
    ]


def _text_submission(content: str | None) -> bool:
    """An assistant turn that writes a submission object as text instead of calling submit_result."""
    text = (content or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return False
    try:
        written = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return False
    return isinstance(written, dict) and set(written) >= SUBMISSION_KEYS


def _last_output(calls: list[tuple[dict, str | None]], name: str) -> dict | None:
    """The last accepted output of a tool, the one the model acted on after any retry."""
    outputs = [json.loads(reply) for call, reply in calls if call["function"]["name"] == name and not _refused(reply)]
    return outputs[-1] if outputs else None


def submission_error_kind(reply: str | None) -> str:
    """A refused submission's kind across contracts: receipt, fields:<names> (v2 validation or v3 'Fix ...'), or
    the first line of any other refusal."""
    if reply is None:
        return "unanswered"
    text = ERROR_HEAD.sub("", reply)
    first = text.split("\n")[0]
    if "inapplicable receipt" in first.lower():
        return "receipt"
    to_fix = FIELDS_TO_FIX.search(first)
    if to_fix:
        return "fields:" + ",".join(sorted(name.strip() for name in to_fix.group(1).split(",")))
    if "validation error" in first:
        return "fields:" + ",".join(sorted({line.strip() for line in text.split("\n")[1:] if line[:1].isalnum()}))
    return first


def _text_turns(messages: list[dict]) -> list[int]:
    """Indices of assistant turns that answered in text with no tool call."""
    return [
        k
        for k, m in enumerate(messages)
        if m["role"] == "assistant" and not m.get("tool_calls") and (m.get("content") or "").strip()
    ]


def _known_receipts(calls: list[tuple[dict, str | None]]) -> set[str]:
    receipts = set()
    for _, reply in calls:
        if not _refused(reply):
            output = json.loads(reply)
            receipts |= {output[key] for key in ("qc_id", "receipt_id") if isinstance(output.get(key), str)}
    return receipts


def _close(written, measured) -> bool:
    if isinstance(measured, dict):
        return (
            isinstance(written, dict)
            and written.keys() == measured.keys()
            and all(written[k] == measured[k] for k in measured)
        )
    return written == measured


def _labels_in_committed_order(submission: dict, contrast: list[str]) -> bool:
    """Both contracts ask for the committed condition order; an abstention may instead leave the labels empty."""
    labels = submission.get("condition_labels")
    return labels == contrast or (submission.get("status") == "abstain" and labels == [])


def episode_record(row: dict, verifier: VerifierSpec, contract_version: str) -> dict:
    """Plan, recovery and submission events of one native episode, judged against the goal and required plan."""
    if contract_version not in ADDRESSABLE_CAUSES:
        raise ValueError(f"no addressability table for contract {contract_version}")
    messages = row["messages"]
    goal = messages[1]["content"].split("\nRecording handle:")[0]
    required = verifier.required_plan
    calls = _tool_calls(messages)
    plan_calls = [(_arguments(call), reply) for call, reply in calls if call["function"]["name"] == "commit_plan"]
    commits = [(_plan(arguments, contract_version), reply) for arguments, reply in plan_calls]
    literals = [literal_minimum((arguments or {}).get("plan")) for arguments, _ in plan_calls]
    submits = [(_arguments(call), reply) for call, reply in calls if call["function"]["name"] == "submit_result"]
    accepted = next((plan for plan, reply in commits if not _refused(reply)), None)
    first = commits[0][0] if commits else None
    refusals = [reply for _, reply in commits if _refused(reply)]
    measured = _last_output(calls, "compute_spectrum")
    qc = _last_output(calls, "summarize_qc")
    receipts = _known_receipts(calls)
    final = [m for m in messages if m["role"] == "assistant"][-1]
    recorded = next((args for args, reply in submits if not _refused(reply)), None)
    wording, _, goal_minimum = stated_minimum(goal)
    if goal_minimum != required.minimum_count:
        raise ValueError(
            f"{row['id']}: goal asks for {goal_minimum} windows, verifier requires {required.minimum_count}"
        )
    flags_supplied = _flags_supplied(calls)
    refused_at = next(
        (k for k, m in enumerate(messages) if m["role"] == "tool" and _names_minimum(m["content"])), None
    )
    later_text = (
        ""
        if refused_at is None
        else " ".join(m.get("content") or "" for m in messages[refused_at:] if m["role"] == "assistant")
    )
    submit_errors = [submission_error_kind(reply) for _, reply in submits if _refused(reply)]
    text_turns = _text_turns(messages)
    after_text = _tool_calls(messages[text_turns[0] + 1 :]) if text_turns else []
    submits_after_text = [reply for call, reply in after_text if call["function"]["name"] == "submit_result"]
    return {
        "task_id": row["id"],
        "contract_version": contract_version,
        "required_plan": required.model_dump(mode="json"),
        "goal": goal,
        "wording": wording,
        "required_minimum": required.minimum_count,
        "flags_supplied": flags_supplied,
        "solved": bool(row["success"]),
        "grade_reason": row["info"].get("eeg_grade_reason"),
        "commit_attempts": len(commits),
        "first_plan_parsed": first is not None,
        "first_minimum": None if first is None else first.minimum_count,
        "first_minimum_error": None if first is None else minimum_error(goal, first.minimum_count),
        "first_literal": None if contract_version != "v4" or not literals else literals[0],
        "first_literal_reading": None
        if contract_version != "v4" or not literals or literals[0] is None
        else literal_reading(goal, literals[0]),
        "normalized_commits": [] if contract_version != "v4" else _reported_window_counts(plan_calls, literals),
        "first_plan_other_fields": []
        if first is None
        else [name for name in _wrong_fields(first, required, flags_supplied) if name != "minimum_count"],
        "plan_refusals": refusals,
        "correct_plan_after_refusal": bool(refusals)
        and accepted is not None
        and not _wrong_fields(accepted, required, flags_supplied),
        "reads_minimum_as_seconds": bool(COUNT_READ_AS_SECONDS.search(later_text)),
        "recovery_attempts": max(len(commits) - 1, 0) if refusals else 0,
        "accepted_plan_correct": None if accepted is None else not _wrong_fields(accepted, required, flags_supplied),
        "accepted_minimum_error": None if accepted is None else minimum_error(goal, accepted.minimum_count),
        "qc_abstention": None if qc is None else qc.get("abstention_reason"),
        "measured_abstention": None if measured is None else measured.get("abstention_reason"),
        "measured": measured,
        "submit_attempts": len(submits),
        "submit_errors": submit_errors,
        "submission_recorded": recorded is not None,
        "invented_receipt": any(
            isinstance((args or {}).get("submission"), dict) and args["submission"].get("receipt_id") not in receipts
            for args, _ in submits
        ),
        "recorded_values_copied_exactly": None
        if recorded is None or measured is None or measured.get("abstention_reason") is not None
        else all(
            _close(recorded["submission"].get(key), measured.get(key))
            for key in ("condition_values", "contrast_value", "direction")
        ),
        "recorded_labels_in_committed_order": None
        if recorded is None
        else _labels_in_committed_order(recorded["submission"], required.contrast),
        "plan_field_errors": sorted(
            {name for plan, _ in commits if plan is not None for name in _wrong_fields(plan, required, flags_supplied)}
            - {"minimum_count"}
        ),
        "repeated_submit_error": max(Counter(submit_errors).values(), default=0) > 1,
        "text_replies": len(text_turns),
        "continued_after_text": bool(text_turns)
        and any(m["role"] == "assistant" for m in messages[text_turns[0] + 1 :]),
        "submitted_after_text": bool(submits_after_text),
        "recorded_after_text": any(not _refused(reply) for reply in submits_after_text),
        "ended_on_text": not final.get("tool_calls"),
        "text_submission": not final.get("tool_calls") and _text_submission(final.get("content")),
        "truncated": bool(row["truncated"]),
        "tool_attempts": row["info"].get("eeg_tool_attempts"),
    }


def primary_cause(record: dict) -> str | None:
    """The first fatal event of a failed episode; None for a solved one."""
    if record["solved"]:
        return None
    if record["plan_refusals"] and record["accepted_plan_correct"] is None:
        return "minimum_refused_then_abandoned" if _minimum_refusal(record) else "other"
    if record["accepted_plan_correct"] is False:
        if record["plan_refusals"] and _minimum_refusal(record) and record["accepted_minimum_error"]:
            return "minimum_refused_then_wrong_recommit"
        if record["accepted_minimum_error"] is not None:
            return "minimum_unit_silently_accepted"
        return "plan_field_wrong"
    if record["invented_receipt"] and not record["submission_recorded"]:
        return "invented_receipt"
    if record["submit_errors"] and not record["submission_recorded"]:
        if all(error == OMITTED_REASON for error in record["submit_errors"]):
            return "abstention_reason_omitted"
        return "repeated_after_explicit_error"
    if record["submission_recorded"] and record["recorded_values_copied_exactly"] is False:
        return "copied_values_altered"
    if record["submission_recorded"] and record["recorded_labels_in_committed_order"] is False:
        return "condition_labels_reordered"
    if not record["submission_recorded"]:
        if record["qc_abstention"] or record["measured_abstention"]:
            return "abstention_not_submitted"
        if record["text_submission"]:
            return "submission_written_as_text"
    return "other"


def failure_bucket(record: dict) -> str | None:
    """addressable when every failing event lacked its fact at the point of use; else training_candidate."""
    if record["solved"]:
        return None
    addressable = ADDRESSABLE_CAUSES[record["contract_version"]]
    if (
        primary_cause(record) in addressable
        and not record["plan_field_errors"]
        and not record["repeated_submit_error"]
    ):
        return "addressable"
    return "training_candidate"


def _minimum_refusal(record: dict) -> bool:
    return any(_names_minimum(reply) for reply in record["plan_refusals"])


def _ids(records, predicate, limit=5):
    return sorted(r["task_id"] for r in records if predicate(r))[:limit]


def cohort_summary(records: list[dict]) -> dict:
    (version,) = {r["contract_version"] for r in records}
    failed = [r for r in records if not r["solved"]]
    causes = Counter(primary_cause(r) for r in failed)
    by_wording = {}
    for wording in sorted({r["wording"] for r in records}):
        group = [r for r in records if r["wording"] == wording]
        by_wording[wording] = {
            "cases": len(group),
            "first_minimum_errors": dict(
                Counter(r["first_minimum_error"] or "correct" for r in group if r["first_plan_parsed"])
            ),
            "accepted_plan_correct": sum(r["accepted_plan_correct"] is True for r in group),
            "solved": sum(r["solved"] for r in group),
        }
    refused = [r for r in records if r["plan_refusals"]]
    return {
        "contract_version": version,
        "cases": len(records),
        "solved": sum(r["solved"] for r in records),
        "grade_reasons": dict(Counter(r["grade_reason"] for r in records)),
        "minimum": {
            "by_wording": by_wording,
            "unit_errors_in_first_plan": {
                kind: sum(r["first_minimum_error"] == kind for r in records) for kind in UNIT_ERRORS
            },
            "seconds_to_windows_errors": sum(
                r["first_minimum_error"] in {"seconds_as_windows", "seconds_multiplied"} for r in records
            ),
            "other_minimum_errors": sum(r["first_minimum_error"] == "other_minimum" for r in records),
            "unit_errors_in_accepted_plan": sum(r["accepted_minimum_error"] in UNIT_ERRORS for r in records),
            "examples": {
                kind: _ids(records, lambda r, kind=kind: r["first_minimum_error"] == kind)
                for kind in (*UNIT_ERRORS, "other_minimum")
            },
        },
        "literal_minimum": None
        if version != "v4"
        else {
            "first_plan_readings": {
                wording: dict(Counter(r["first_literal_reading"] or "missing" for r in group))
                for wording in sorted({r["wording"] for r in records})
                for group in [[r for r in records if r["wording"] == wording and r["commit_attempts"]]]
            },
            "reconciled_commits": sum(len(r["normalized_commits"]) for r in records),
            "normalization_disagreements": _ids(
                records, lambda r: any(ours != theirs for ours, theirs in r["normalized_commits"])
            ),
            "examples": {
                reading: _ids(records, lambda r, reading=reading: r["first_literal_reading"] == reading)
                for reading in LITERAL_READINGS[1:]
            },
        },
        "plan_rejections": {
            "episodes": len(refused),
            "refusals": sum(len(r["plan_refusals"]) for r in records),
            "messages": dict(Counter(reply.split("\n")[0] for r in records for reply in r["plan_refusals"])),
            "recovery_attempts": sum(r["recovery_attempts"] for r in records),
            "episodes_that_retried": sum(r["recovery_attempts"] > 0 for r in refused),
            "recovered_to_required_plan": sum(r["accepted_plan_correct"] is True for r in refused),
            "recovered_to_wrong_plan": sum(r["accepted_plan_correct"] is False for r in refused),
            "never_accepted": sum(r["accepted_plan_correct"] is None for r in refused),
            "solved_after_rejection": sum(r["solved"] for r in refused),
            "replies_reading_minimum_as_seconds": sum(r["reads_minimum_as_seconds"] for r in refused),
            "examples": _ids(refused, lambda r: True),
        },
        "submissions": {
            "attempted": sum(r["submit_attempts"] > 0 for r in records),
            "recorded": sum(r["submission_recorded"] for r in records),
            "missing": sum(r["submit_attempts"] == 0 for r in records),
            "malformed_attempts": dict(Counter(error for r in records for error in r["submit_errors"])),
            "resubmissions_after_refusal": sum(
                r["submit_attempts"] - 1 for r in records if r["submit_errors"] and r["submit_attempts"] > 1
            ),
            "malformed_then_recorded": sum(bool(r["submit_errors"]) and r["submission_recorded"] for r in records),
            "malformed_never_recorded": sum(
                bool(r["submit_errors"]) and not r["submission_recorded"] for r in records
            ),
            "written_as_text": sum(r["text_submission"] for r in records),
            "invented_receipt": sum(r["invented_receipt"] for r in records),
            "recorded_values_rounded": dict(
                Counter(
                    "solved" if r["solved"] else r["grade_reason"]
                    for r in records
                    if r["recorded_values_copied_exactly"] is False
                )
            ),
            "labels_out_of_committed_order": sum(r["recorded_labels_in_committed_order"] is False for r in records),
            "examples": {
                "missing": _ids(records, lambda r: r["submit_attempts"] == 0),
                "written_as_text": _ids(records, lambda r: r["text_submission"]),
                "malformed_never_recorded": _ids(
                    records, lambda r: bool(r["submit_errors"]) and not r["submission_recorded"]
                ),
            },
        },
        "failure_causes": {
            cause: {
                "episodes": n,
                "addressable_by_instructions_or_feedback": cause in ADDRESSABLE_CAUSES[version],
                "examples": _ids(failed, lambda r, cause=cause: primary_cause(r) == cause),
            }
            for cause, n in causes.most_common()
        },
        "split": {
            bucket: {
                "episodes": sum(failure_bucket(r) == bucket for r in failed),
                "examples": _ids(failed, lambda r, bucket=bucket: failure_bucket(r) == bucket),
            }
            for bucket in ("addressable", "training_candidate")
        },
        "text_reply_recovery": {
            "episodes_with_text_reply": sum(r["text_replies"] > 0 for r in records),
            "continued_after_text": sum(r["continued_after_text"] for r in records),
            "submitted_after_text": sum(r["submitted_after_text"] for r in records),
            "recorded_after_text": sum(r["recorded_after_text"] for r in records),
            "solved_after_text": sum(r["text_replies"] > 0 and r["solved"] for r in records),
            "examples": _ids(records, lambda r: r["recorded_after_text"]),
        },
        "submission_error_recovery": {
            "episodes_with_refused_submission": sum(bool(r["submit_errors"]) for r in records),
            "kinds": dict(Counter(kind for r in records for kind in r["submit_errors"])),
            "recorded_after_refusal": sum(bool(r["submit_errors"]) and r["submission_recorded"] for r in records),
            "solved_after_refusal": sum(bool(r["submit_errors"]) and r["solved"] for r in records),
        },
        "training_signals": {
            "plan_field_errors": dict(Counter(name for r in failed for name in r["plan_field_errors"])),
            "repeated_submit_error": sum(r["repeated_submit_error"] for r in failed),
            "examples": _ids(failed, lambda r: bool(r["plan_field_errors"]) or r["repeated_submit_error"]),
        },
    }


def _contract_version(meta: dict) -> str:
    version = (meta.get("env_kwargs") or {}).get("contract_version")
    if version is None:
        raise ValueError("trajectory meta row records no env_kwargs.contract_version")
    return version


def audit(trajectories: Path, dataset: Path) -> dict:
    verifiers = {
        row["task_id"]: VerifierSpec.model_validate_json(row["verifier_spec"])
        for row in map(json.loads, dataset.read_text().splitlines())
    }
    text = (
        gzip.decompress(trajectories.read_bytes()).decode()
        if trajectories.suffix == ".gz"
        else trajectories.read_text()
    )
    lines = [json.loads(line) for line in text.splitlines()]
    metas = [row for row in lines if row.get("type") == "meta"]
    if len(metas) != 1:
        raise ValueError(f"expected one meta row, found {len(metas)}")
    version = _contract_version(metas[0])
    rows = [row for row in lines if row.get("type") == "episode"]
    if sorted(row["id"] for row in rows) != sorted(verifiers):
        raise ValueError("trajectories and dataset name different tasks")
    records = [episode_record(row, verifiers[row["id"]], version) for row in rows]
    return {"contract_version": version, "summary": cohort_summary(records), "episodes": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectories", required=True, type=Path, help="Native trajectories JSONL (or .jsonl.gz) of one cohort"
    )
    parser.add_argument("--dataset", required=True, type=Path, help="Frozen development.jsonl of the same cohort")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.trajectories, args.dataset)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
