"""The local prompted-base proxy mirrors the native environment, keeps its budgets, and sorts failures into the §5
categories."""

import json
from typing import get_args

import pytest

from projects.eeg.contracts.records import AnalysisPlan, VerifierSpec
from projects.eeg.contracts.spectral_tools import SpectralContractVersion
from projects.eeg.evaluation.analytic import build_alpha_recording
from projects.eeg.evaluation.cases import write_public_case
from projects.eeg.evaluation.local_base import (
    BUDGET_SPENT,
    EMPTY_TURN_NUDGE,
    LENGTH_CUTOFF_NUDGE,
    PLAN_FIELD_CATEGORY,
    TOOLS,
    classify_failure,
    opening_messages,
    run_episode,
)
from projects.eeg.evaluation.minimum_pairs_audit import verbatim_submission

VERSIONS = get_args(SpectralContractVersion)

REQUIRED = AnalysisPlan(
    protocol_id="alpha_welch_v0",
    roi_profile="posterior4",
    contrast=["eyes_closed", "eyes_open"],
    condition_map={"S 1": "eyes_open", "S 2": "eyes_closed"},
    minimum_count=10,
    apply_supplied_flags=True,
)
WRONG_VALUES = {
    "roi_profile": "occipital2",
    "minimum_count": 20,
    "contrast": ["eyes_open", "eyes_closed"],
    "condition_map": {"A": "eyes_open", "B": "eyes_closed"},
    "apply_supplied_flags": False,
}


def _result(*calls, success=False, reason="incorrect_plan"):
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "c", "function": {"name": n, "arguments": json.dumps(a)}}]}
        for n, a in calls
    ]
    return {"success": success, "reason": reason, "messages": messages}


def _plan(**changes):
    return REQUIRED.model_copy(update=changes).model_dump(mode="json")


@pytest.fixture(scope="module")
def case_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("local_base")
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0}, channels=("O1", "O2", "P3", "P4"))
    case = write_public_case(root, "proxy", rec, "alpha_compare", "Compare alpha power, eyes closed versus eyes open.")
    plan = REQUIRED.model_copy(update={"condition_map": rec.condition_map})
    verifier = VerifierSpec(
        task_id=case.task_id,
        input_digest=case.input_digest,
        registry_version=case.registry_version,
        required_plan=plan,
    )
    return root, case, verifier


@pytest.mark.parametrize("version", VERSIONS)
def test_proxy_matches_native_prompt_tools_and_opening(tmp_path, case_root, version):
    native = pytest.importorskip("projects.eeg.environment.native", reason="native environment needs halo and torch")
    root, case, verifier = case_root
    environment = native.EEGEnvironment(public_root=str(root), contract_version=version)
    assert environment.get_tools_schema() == TOOLS[version]
    trajectory = environment._reset_single(case.goal, {"task_id": case.task_id, "answer": verifier.model_dump_json()})
    opening = [{"role": m.role, "content": m.content} for m in trajectory.messages]
    assert opening == opening_messages(case, version)


def test_proxy_nudges_match_native():
    protocol = pytest.importorskip(
        "halo.environments.protocols.native_tool_use", reason="native environment needs halo and torch"
    )
    assert EMPTY_TURN_NUDGE == protocol.NativeToolUseEnvironment.EMPTY_TURN_NUDGE_NO_REASONING
    assert LENGTH_CUTOFF_NUDGE == protocol.NativeToolUseEnvironment.LENGTH_CUTOFF_NUDGE


def test_versions_are_the_contract_literal():
    assert tuple(TOOLS) == VERSIONS


def _turn(*calls, content=None, tokens=100, finish_reason=None):
    message = {"role": "assistant"}
    if content is not None:
        message["content"] = content
    if calls:
        message["tool_calls"] = [
            {"id": f"c{k}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            for k, (name, args) in enumerate(calls)
        ]
    reason = finish_reason or ("tool_calls" if calls else "stop")
    return {"message": message, "finish_reason": reason, "completion_tokens": tokens}


def _scripted(turns):
    """A Chat that replays `turns` in order and records the tools it was offered."""
    sent = []

    def chat(messages, tools):
        sent.append((len(messages), tools))
        return turns[len(sent) - 1]

    chat.sent = sent
    return chat


def _inspect(case):
    return ("inspect_recording", {"recording_handle": case.recording_handle})


@pytest.mark.parametrize("version", VERSIONS)
def test_each_version_offers_its_own_tools(case_root, version):
    root, case, verifier = case_root
    chat = _scripted([_turn(content="done"), _turn(content="still done")])
    result = run_episode(chat, root, case.task_id, verifier, version)
    assert sum(message["role"] == "assistant" for message in result["messages"]) == (
        2 if version in {"v3", "v4"} else 1
    )
    assert chat.sent[0][1] == TOOLS[version]


def test_turn_starts_only_while_a_full_turn_fits_the_episode_budget(case_root):
    root, case, verifier = case_root
    chat = _scripted([_turn(_inspect(case), tokens=1000)] * 5)
    result = run_episode(chat, root, case.task_id, verifier, "v2")
    assert (len(chat.sent), result["stop"], result["completion_tokens"]) == (4, "token_limit", 4000)


def test_turn_that_leaves_exactly_one_full_turn_continues(case_root):
    root, case, verifier = case_root
    chat = _scripted([_turn(_inspect(case), tokens=1024)] * 3 + [_turn(content="done", tokens=1024)])
    result = run_episode(chat, root, case.task_id, verifier, "v2")
    assert (len(chat.sent), result["stop"]) == (4, "no_tool_call")


def test_calls_past_the_tool_budget_in_one_turn_are_not_run(case_root):
    root, case, verifier = case_root
    chat = _scripted([_turn(*[_inspect(case)] * 9)])
    result = run_episode(chat, root, case.task_id, verifier, "v2")
    tool_messages = [m for m in result["messages"] if m["role"] == "tool"]
    assert (result["stop"], result["tool_calls"], len(tool_messages)) == ("tool_limit", 9, 8)
    assert all(m["content"] != BUDGET_SPENT for m in tool_messages)


def test_budget_spans_turns(case_root):
    root, case, verifier = case_root
    chat = _scripted([_turn(*[_inspect(case)] * 5), _turn(*[_inspect(case)] * 5)])
    result = run_episode(chat, root, case.task_id, verifier, "v2")
    contents = [m["content"] for m in result["messages"] if m["role"] == "tool"]
    assert contents[-2:] == [BUDGET_SPENT, BUDGET_SPENT]
    assert contents[:8].count(BUDGET_SPENT) == 0
    assert (result["stop"], result["tool_calls"]) == ("tool_limit", 10)


def test_turn_limit_ends_the_episode(case_root):
    root, case, verifier = case_root
    chat = _scripted([_turn(_inspect(case), tokens=1)] + [_turn(tokens=1)] * 20)
    result = run_episode(chat, root, case.task_id, verifier, "v2")
    assert (len(chat.sent), result["stop"]) == (10, "turn_limit")


def test_empty_and_cut_turns_are_nudged(case_root):
    root, case, verifier = case_root
    chat = _scripted([_turn(), _turn(content="partial", finish_reason="length"), _turn(content="done")])
    result = run_episode(chat, root, case.task_id, verifier, "v2")
    nudges = [m["content"] for m in result["messages"] if m["role"] == "user"][1:]
    assert nudges == [EMPTY_TURN_NUDGE, LENGTH_CUTOFF_NUDGE]
    assert result["stop"] == "no_tool_call"


def _verbatim_v2_turns(case, plan):
    """Turns that inspect, assess, commit `plan`, compute and copy the output, each reading the previous result."""

    def chat(messages, tools):
        outputs = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        handle = case.recording_handle
        step = len(outputs)
        if step == 0:
            return _turn(("inspect_recording", {"recording_handle": handle}))
        if step == 1:
            return _turn(
                (
                    "summarize_qc",
                    {
                        "recording_handle": handle,
                        "roi_profile": plan.roi_profile,
                        "apply_supplied_flags": plan.apply_supplied_flags,
                    },
                )
            )
        if step == 2:
            arguments = {
                "recording_handle": handle,
                "qc_id": outputs[1]["qc_id"],
                "plan": plan.model_dump(mode="json"),
            }
            return _turn(("commit_plan", arguments))
        if step == 3:
            return _turn(("compute_spectrum", {"plan_id": outputs[2]["plan_id"]}))
        submission = verbatim_submission(case.task_id, plan, outputs[2]["plan_id"], outputs[1], outputs[3])
        return _turn(("submit_result", {"submission": submission.model_dump(mode="json")}))

    return chat


def test_scripted_v2_trajectory_solves(case_root):
    root, case, verifier = case_root
    result = run_episode(_verbatim_v2_turns(case, verifier.required_plan), root, case.task_id, verifier, "v2")
    assert (result["success"], result["stop"], result["tool_calls"]) == (True, "submitted", 5)


def test_scripted_v2_trajectory_with_a_wrong_plan_fails(case_root):
    root, case, verifier = case_root
    wrong = verifier.required_plan.model_copy(update={"contrast": verifier.required_plan.contrast[::-1]})
    result = run_episode(_verbatim_v2_turns(case, wrong), root, case.task_id, verifier, "v2")
    assert (result["success"], result["reason"]) == (False, "incorrect_plan")
    assert classify_failure(result, verifier.required_plan, has_flags=False, contract_version="v2") == ["wrong_order"]


def test_category_keys_are_plan_fields():
    assert set(PLAN_FIELD_CATEGORY) == set(AnalysisPlan.model_fields)


@pytest.mark.parametrize("field", WRONG_VALUES)
def test_first_attempted_plan_names_the_wrong_field(field):
    result = _result(
        ("commit_plan", {"plan": _plan(**{field: WRONG_VALUES[field]})}), ("commit_plan", {"plan": _plan()})
    )
    assert classify_failure(result, REQUIRED, has_flags=True, contract_version="v2") == [PLAN_FIELD_CATEGORY[field]]


@pytest.mark.parametrize("version", VERSIONS)
def test_flag_choice_without_supplied_flags_is_moot_in_v0_and_accepted_after(version):
    plan = _plan(apply_supplied_flags=False, minimum_count=20)
    if version == "v4":
        plan["minimum"] = {"amount": plan.pop("minimum_count"), "unit": "windows"}
    result = _result(("commit_plan", {"plan": plan}))
    expected = ["wrong_minimum", "moot_flags"] if version == "v0" else ["wrong_minimum"]
    assert classify_failure(result, REQUIRED, has_flags=False, contract_version=version) == expected


def test_event_codes_in_contrast_are_not_an_order_error():
    result = _result(("commit_plan", {"plan": _plan(contrast=["S 2", "S 1"])}))
    assert classify_failure(result, REQUIRED, has_flags=True, contract_version="v2") == ["contrast_not_labels"]


def test_success_has_no_category():
    assert (
        classify_failure(
            _result(("commit_plan", {"plan": _plan(minimum_count=20)}), success=True),
            REQUIRED,
            has_flags=True,
            contract_version="v2",
        )
        == []
    )


def test_unparseable_plan_is_malformed():
    assert classify_failure(
        _result(("commit_plan", {"plan": {"roi_profile": "posterior4"}})),
        REQUIRED,
        has_flags=True,
        contract_version="v2",
    ) == ["malformed_call"]


def test_non_json_arguments_are_malformed():
    result = {
        "success": False,
        "reason": "missing_plan",
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [{"id": "c", "function": {"name": "commit_plan", "arguments": "{plan: posterior4"}}],
            }
        ],
    }
    assert classify_failure(result, REQUIRED, has_flags=True, contract_version="v2") == ["malformed_call"]


def test_tool_call_left_as_text_is_malformed():
    result = _result(("inspect_recording", {"recording_handle": "r"}), reason="missing_submission_or_evidence")
    result["messages"].append({"role": "assistant", "content": '<tool_call>\n{"name": "commit_plan"\n</tool_call>'})
    assert classify_failure(result, REQUIRED, has_flags=True, contract_version="v2") == ["malformed_call"]


def test_right_plan_without_submit_is_no_submission():
    result = _result(("commit_plan", {"plan": _plan()}), reason="missing_submission_or_evidence")
    assert classify_failure(result, REQUIRED, has_flags=True, contract_version="v2") == ["no_submission"]


def test_right_plan_and_submit_falls_back_to_grade_reason():
    result = _result(("commit_plan", {"plan": _plan()}), ("submit_result", {"submission": {}}), reason="values")
    assert classify_failure(result, REQUIRED, has_flags=True, contract_version="v2") == ["grade:values"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
