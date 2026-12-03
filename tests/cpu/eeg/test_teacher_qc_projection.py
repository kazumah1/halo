import json
from copy import deepcopy

import pytest

from projects.eeg.halo.teacher_qc_projection import project_terminal_qc


@pytest.fixture
def terminal_qc_trajectory():
    return {
        "termination": "submitted",
        "nudged": False,
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "goal"},
            {"role": "assistant", "content": None},
            {"role": "tool", "content": "recording"},
            {"role": "assistant", "content": None},
            {"role": "tool", "content": "quality summary"},
            {
                "role": "assistant",
                "content": "The requested channels are insufficient. I will submit an abstention.",
                "tool_calls": [
                    {
                        "id": "submit",
                        "function": {
                            "name": "submit_result",
                            "arguments": json.dumps(
                                {
                                    "submission": {
                                        "status": "abstain",
                                        "plan_id": None,
                                        "abstention_reason": "insufficient_roi_channels",
                                    }
                                }
                            ),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "submit", "content": '{"recorded": true}'},
        ],
    }


def test_projection_changes_only_terminal_prose(terminal_qc_trajectory):
    original = deepcopy(terminal_qc_trajectory)
    expected = deepcopy(original)
    expected["messages"][-2]["content"] = None
    assert project_terminal_qc(terminal_qc_trajectory) == expected
    assert terminal_qc_trajectory == original


@pytest.mark.parametrize("defect", ["early_prose", "nudge", "refused", "wrong_call_id", "measured", "later_turn"])
def test_projection_refuses_other_trajectory_changes(terminal_qc_trajectory, defect):
    messages = terminal_qc_trajectory["messages"]
    if defect == "early_prose":
        messages[2]["content"] = "I will inspect the recording."
    if defect == "nudge":
        terminal_qc_trajectory["nudged"] = True
    if defect == "refused":
        messages[-1]["content"] = '{"recorded":false}'
    if defect == "wrong_call_id":
        messages[-1]["tool_call_id"] = "another-call"
    if defect == "measured":
        submit = messages[-2]["tool_calls"][0]["function"]
        submission = json.loads(submit["arguments"])
        submission["submission"]["abstention_reason"] = "insufficient_clean_windows"
        submit["arguments"] = json.dumps(submission)
    if defect == "later_turn":
        messages.append({"role": "assistant", "content": "I submitted the result."})
    assert project_terminal_qc(terminal_qc_trajectory) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
