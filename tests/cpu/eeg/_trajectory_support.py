"""Native transcripts built call by call in the archived trajectory format, for the trajectory audit tests."""

import json

from projects.eeg.contracts.records import AnalysisPlan, VerifierSpec
from projects.eeg.contracts.spectral_tools import (
    MINIMUM_COUNT_GUIDANCE,
    MINIMUM_REQUEST_GUIDANCE,
    SUBMISSION_REASON_GUIDANCE,
    SUBMISSION_RECEIPT_GUIDANCE,
    SUBMISSION_TEXT_NUDGE,
)
from projects.eeg.evaluation.trajectory_audit import episode_record

TASK = "t-audit"
MINIMUM_REFUSAL = "Error: minimum_count must be one of [10, 20]."
MINIMUM_REFUSAL_V3 = f"{MINIMUM_REFUSAL} {MINIMUM_COUNT_GUIDANCE}"
REASON_REFUSAL_V3 = (
    "Error: Result unrecorded. Fix abstention_reason in submit_result and try again. "
    f"{SUBMISSION_REASON_GUIDANCE} {SUBMISSION_RECEIPT_GUIDANCE}"
)
MINIMUM_REFUSAL_V4 = (
    "Error: The requested minimum must resolve to one of [10, 20] clean two-second windows per condition. "
    f"{MINIMUM_REQUEST_GUIDANCE}"
)
ODD_SECONDS_REFUSAL = "Error: A minimum in seconds must be a multiple of two for this protocol."
RECEIPT_REFUSAL_V3 = f"Error: Unknown or inapplicable receipt. {SUBMISSION_RECEIPT_GUIDANCE}"
MEASURED = {
    "receipt_id": "r-measured",
    "condition_values": {"eyes_closed": 8.178915486628954, "eyes_open": 2.085971163763096},
    "condition_unit": "uV2",
    "abstention_reason": None,
    "contrast_value": 5.933874201226663,
    "contrast_unit": "dB",
    "direction": "first_higher",
}


def required_plan(minimum_count=10, apply_supplied_flags=True):
    return AnalysisPlan(
        protocol_id="alpha_welch_v0",
        roi_profile="posterior4",
        contrast=["eyes_closed", "eyes_open"],
        condition_map={"S 1": "eyes_open", "S 2": "eyes_closed"},
        minimum_count=minimum_count,
        apply_supplied_flags=apply_supplied_flags,
    )


class Episode:
    """A native transcript built call by call, in the archived trajectory format."""

    def __init__(self, goal, bad_channels=(), version="v2", task_id=TASK):
        self.version = version
        self.task_id = task_id
        self.messages = [
            {"role": "system", "content": "prompt"},
            {"role": "user", "content": f"{goal}\nRecording handle: rec-{TASK}"},
        ]
        self.call("inspect_recording", {"recording_handle": f"rec-{TASK}"}, {"bad_channels": list(bad_channels)})
        self.call("summarize_qc", {"recording_handle": f"rec-{TASK}"}, {"qc_id": "q-1", "abstention_reason": None})

    def call(self, name, arguments, reply):
        call_id = f"c{len(self.messages)}"
        self.messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": call_id, "function": {"name": name, "arguments": json.dumps(arguments)}}],
            }
        )
        content = reply if isinstance(reply, str) else json.dumps(reply)
        self.messages.append({"role": "tool", "name": name, "tool_call_id": call_id, "content": content})
        return self

    def commit(self, plan, reply=None):
        return self.call("commit_plan", {"plan": plan.model_dump(mode="json")}, reply or {"plan_id": "p-1"})

    def commit_literal(self, plan, amount, unit, reply=None):
        """A v4 commit: the plan's minimum_count replaced by the literal amount and unit."""
        fields = plan.model_dump(mode="json", exclude={"minimum_count"})
        arguments = {"plan": fields | {"minimum": {"amount": amount, "unit": unit}}}
        return self.call("commit_plan", arguments, reply or {"plan_id": "p-1", "minimum_count": plan.minimum_count})

    def compute(self):
        return self.call("compute_spectrum", {"plan_id": "p-1"}, MEASURED)

    def submit(self, reply=None, **changes):
        submission = {
            "task_id": TASK,
            "plan_id": "p-1",
            "status": "ok",
            "condition_labels": ["eyes_closed", "eyes_open"],
            **{
                key: MEASURED[key] for key in ("condition_values", "condition_unit", "contrast_value", "contrast_unit")
            },
            "direction": MEASURED["direction"],
            "abstention_reason": None,
            "receipt_id": MEASURED["receipt_id"],
            **changes,
        }
        return self.call("submit_result", {"submission": submission}, reply or {"accepted": True})

    def text(self, content):
        self.messages.append({"role": "assistant", "content": content})
        return self

    def nudge(self):
        self.messages.append({"role": "user", "content": SUBMISSION_TEXT_NUDGE})
        return self

    def row(self, solved=False, reason="incorrect_plan"):
        return {
            "type": "episode",
            "id": self.task_id,
            "success": solved,
            "truncated": False,
            "messages": self.messages,
            "info": {"eeg_grade_reason": "accepted" if solved else reason, "eeg_tool_attempts": 0},
        }

    def record(self, required, solved=False, reason="incorrect_plan"):
        return episode_record(self.row(solved, reason), verifier(required, self.task_id), self.version)


def verifier(required, task_id=TASK):
    return VerifierSpec(task_id=task_id, input_digest="0" * 64, registry_version="eeg_v0", required_plan=required)
