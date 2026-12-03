import json
import math
import sys
from types import SimpleNamespace

import pytest

from halo.environments import registry
from halo.environments.rollouts import eval_runner
from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import AnalysisPlan, VerifierSpec
from projects.eeg.data.export_contract import build_contract
from projects.eeg.environment.native import EEGEnvironment
from projects.eeg.fixtures.spectral import build_spectral_fixture
from projects.eeg.halo.evaluate import main as evaluate
from projects.eeg.halo.smoke_inputs import build_evaluation_config, build_smoke_inputs


@pytest.mark.parametrize("version", ["v0", "v1", "v2", "v3", "v4"])
def test_exported_contract_matches_native_prompt_and_tools(tmp_path, version):
    contract = build_contract(version)
    config = build_evaluation_config(tmp_path, contract_version=version)
    env = EEGEnvironment(**config["environment_kwargs"])
    assert contract.system_prompt == env.system_prompt
    assert contract.tools == env.registry.to_openai_tools()
    assert contract.max_turns == env.max_turns
    assert contract.tool_limit == env.max_tool_calls_per_turn
    assert contract.contract_version == env.contract_version


@pytest.fixture
def adapter(tmp_path, request):
    build_spectral_fixture(tmp_path)
    case = load_public_case(tmp_path, "alpha_forward")
    plan = AnalysisPlan(
        protocol_id="alpha_welch_v0",
        roi_profile="posterior4",
        contrast=["eyes_closed", "eyes_open"],
        condition_map=case.condition_map,
        minimum_count=10,
        apply_supplied_flags=True,
    )
    verifier = VerifierSpec(
        task_id=case.task_id,
        input_digest=case.input_digest,
        registry_version=case.registry_version,
        required_plan=plan,
    )
    version = getattr(request, "param", "v0")
    env = EEGEnvironment(
        public_root=str(tmp_path), max_turns=10 if version in {"v3", "v4"} else 4, contract_version=version
    )
    ids, steps = env.reset([case.goal], [{"task_id": case.task_id, "answer": verifier.model_dump_json()}])
    assert "required_plan" not in json.dumps(steps[0].observation)
    yield env, ids[0], case, plan
    env.cleanup(ids)
    env.close()


def _call(env, episode, name, arguments):
    context = {
        "tool_calls": [
            {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
        ]
    }
    return env.step([episode], [""], [context])[0]


def _measure(env, episode, case, plan):
    common = {"recording_handle": case.recording_handle}
    qc = _call(
        env,
        episode,
        "summarize_qc",
        common | {"roi_profile": plan.roi_profile, "apply_supplied_flags": plan.apply_supplied_flags},
    )
    qc_id = json.loads(qc.observation[-1]["content"])["qc_id"]
    commit = _call(env, episode, "commit_plan", common | {"qc_id": qc_id, "plan": plan.model_dump(mode="json")})
    plan_id = json.loads(commit.observation[-1]["content"])["plan_id"]
    measured = _call(env, episode, "compute_spectrum", {"plan_id": plan_id})
    data = json.loads(measured.observation[-1]["content"])
    submission = {
        "task_id": case.task_id,
        "plan_id": plan_id,
        "status": "ok",
        "condition_labels": plan.contrast,
        "condition_values": {"eyes_closed": 200.0, "eyes_open": 50.0},
        "condition_unit": "uV2",
        "contrast_value": 10 * math.log10(4),
        "contrast_unit": "dB",
        "direction": "first_higher",
        "abstention_reason": None,
        "receipt_id": data["receipt_id"],
    }
    if env.contract_version in {"v2", "v3"}:
        for key in ("condition_values", "condition_unit", "contrast_value", "contrast_unit", "direction"):
            submission[key] = data[key]
    return submission


def test_last_turn_submission_settles_before_truncation(adapter):
    env, episode, case, plan = adapter
    report = _measure(env, episode, case, plan)
    step = _call(env, episode, "submit_result", {"submission": report})
    assert step.done and not step.truncated
    assert step.trajectory.total_reward == 1.0
    assert env.rollout_metrics(step.trajectory)["outcome/solve_rate"] == 1.0


@pytest.mark.parametrize("adapter", ["v1", "v2"], indirect=True)
def test_native_accepts_unflagged_measurement_and_records_the_version(adapter):
    env, episode, case, plan = adapter
    attempted = plan.model_copy(update={"apply_supplied_flags": False})
    report = _measure(env, episode, case, attempted)
    step = _call(env, episode, "submit_result", {"submission": report})
    assert step.trajectory.total_reward == 1.0
    assert step.info["eeg_contract_version"] == env.contract_version


@pytest.mark.parametrize("adapter", ["v2"], indirect=True)
def test_v2_rejects_a_result_computed_for_the_wrong_order(adapter):
    env, episode, case, plan = adapter
    reversed_plan = plan.model_copy(update={"contrast": list(reversed(plan.contrast))})
    report = _measure(env, episode, case, reversed_plan)
    assert report["direction"] == "second_higher"
    assert report["contrast_value"] < 0
    step = _call(env, episode, "submit_result", {"submission": report})
    assert step.done
    assert step.trajectory.total_reward == 0.0
    assert step.info["eeg_grade_reason"] == "incorrect_plan"


def test_native_episodes_isolate_receipts_even_for_same_task(adapter):
    env, first_id, case, plan = adapter
    verifier = VerifierSpec(
        task_id=case.task_id,
        input_digest=case.input_digest,
        registry_version=case.registry_version,
        required_plan=plan,
    )
    ids, _ = env.reset([case.goal], [{"task_id": case.task_id, "answer": verifier.model_dump_json()}])
    second_id = ids[0]
    try:
        first = _measure(env, first_id, case, plan)
        second = _measure(env, second_id, case, plan)
        assert first["plan_id"] != second["plan_id"]
        assert first["receipt_id"] != second["receipt_id"]
        invalid = second | {"receipt_id": first["receipt_id"]}
        refused = _call(env, second_id, "submit_result", {"submission": invalid})
        assert refused.trajectory.total_reward == 0.0
        assert "unknown or inapplicable receipt" in refused.observation[-1]["content"]
        accepted = _call(env, first_id, "submit_result", {"submission": first})
        assert accepted.done and accepted.trajectory.total_reward == 1.0
        assert "_eeg_verifier" not in accepted.info
    finally:
        env.cleanup(ids)


def test_plain_text_does_not_earn_completion_reward(adapter):
    env, episode, _, _ = adapter
    step = env.step([episode], ["The result is 6.02 dB."])[0]
    assert step.done
    assert step.trajectory.total_reward == 0.0


@pytest.mark.parametrize("adapter", ["v3"], indirect=True)
def test_v3_recovers_from_text_and_a_missing_required_field_within_budget(adapter):
    env, episode, case, plan = adapter
    submission = _measure(env, episode, case, plan)
    text = env.step([episode], ["My result is 6.02 dB."])[0]
    assert not text.done and text.info["eeg_tool_attempts"] == 3
    assert text.observation[-1]["role"] == "user" and "submit_result" in text.observation[-1]["content"]
    incomplete = {field: value for field, value in submission.items() if field != "abstention_reason"}
    refused = _call(env, episode, "submit_result", {"submission": incomplete})
    assert not refused.done and refused.info["eeg_tool_attempts"] == 4
    feedback = refused.observation[-1]["content"]
    assert "abstention_reason" in feedback and "null for an ok result" in feedback
    assert submission["receipt_id"] not in feedback
    recovered = _call(env, episode, "submit_result", {"submission": submission})
    assert recovered.done and recovered.trajectory.total_reward == 1.0


@pytest.mark.parametrize("adapter", ["v3"], indirect=True)
def test_v3_text_nudge_is_sent_only_once(adapter):
    env, episode, _, _ = adapter
    first = env.step([episode], ["Let me explain."])[0]
    second = env.step([episode], ["Here is the answer."])[0]
    assert not first.done and second.done
    assert second.trajectory.total_reward == 0.0


@pytest.mark.parametrize("adapter", ["v3"], indirect=True)
def test_v3_text_nudge_respects_the_last_turn(adapter):
    env, episode, _, _ = adapter
    env.max_turns = 1
    step = env.step([episode], ["My result is 6.02 dB."])[0]
    assert step.done and step.trajectory.total_reward == 0.0
    assert step.observation[-1]["role"] == "assistant"


@pytest.mark.parametrize("adapter", ["v2", "v3"], indirect=True)
def test_minimum_refusal_keeps_v2_text_and_supplies_v3_units(adapter):
    env, episode, case, plan = adapter
    common = {"recording_handle": case.recording_handle}
    qc = _call(env, episode, "summarize_qc", common | {"roi_profile": plan.roi_profile, "apply_supplied_flags": True})
    arguments = common | {"qc_id": json.loads(qc.observation[-1]["content"])["qc_id"]}
    wrong = plan.model_copy(update={"minimum_count": 40}).model_dump()
    failed = _call(env, episode, "commit_plan", arguments | {"plan": wrong})
    assert not failed.done
    feedback = failed.observation[-1]["content"]
    if env.contract_version == "v2":
        assert "minimum_count must be one of [10, 20]." in feedback and "seconds" not in feedback
    else:
        assert "two-second windows" in feedback and "40 clean seconds means 20 windows" in feedback
    retry = _call(env, episode, "commit_plan", arguments | {"plan": plan.model_dump()})
    assert "plan_id" in json.loads(retry.observation[-1]["content"])


@pytest.mark.parametrize("adapter", ["v4"], indirect=True)
@pytest.mark.parametrize(("unit", "windows"), [("seconds", 10), ("windows", 20)])
def test_v4_native_commit_converts_stated_seconds_and_keeps_the_required_plan_check(adapter, unit, windows):
    env, episode, case, plan = adapter
    common = {"recording_handle": case.recording_handle}
    qc = _call(env, episode, "summarize_qc", common | {"roi_profile": plan.roi_profile, "apply_supplied_flags": True})
    base = common | {"qc_id": json.loads(qc.observation[-1]["content"])["qc_id"]}
    fields = plan.model_dump(exclude={"minimum_count"})
    wrong = _call(
        env, episode, "commit_plan", base | {"plan": fields | {"minimum": {"amount": 21, "unit": "seconds"}}}
    )
    assert "multiple of two" in wrong.observation[-1]["content"]
    assert not wrong.done
    legacy = _call(env, episode, "commit_plan", base | {"plan": plan.model_dump()})
    assert "minimum" in legacy.observation[-1]["content"] and not legacy.done
    accepted = _call(env, episode, "commit_plan", base | {"plan": fields | {"minimum": {"amount": 20, "unit": unit}}})
    committed = json.loads(accepted.observation[-1]["content"])
    assert committed["minimum_count"] == windows
    measured = _call(env, episode, "compute_spectrum", {"plan_id": committed["plan_id"]})
    data = json.loads(measured.observation[-1]["content"])
    abstention = data["abstention_reason"]
    submission = {
        "task_id": case.task_id,
        "plan_id": committed["plan_id"],
        "status": "abstain" if abstention else "ok",
        "condition_labels": [] if abstention else plan.contrast,
        **{key: value for key, value in data.items() if key not in {"candidate_counts", "accepted_counts"}},
    }
    graded = _call(env, episode, "submit_result", {"submission": submission})
    assert graded.done
    assert graded.trajectory.total_reward == (1.0 if unit == "seconds" else 0.0)


def test_unknown_calls_count_toward_global_budget(adapter):
    env, episode, _, _ = adapter
    calls = [{"id": str(i), "type": "function", "function": {"name": "unknown", "arguments": "{}"}} for i in range(8)]
    step = env.step([episode], [""], [{"tool_calls": calls}])[0]
    assert step.done and step.truncated
    assert step.info["eeg_tool_attempts"] == 8
    assert step.trajectory.total_reward == 0.0


def test_native_evaluator_leaves_budget_for_a_second_tool_turn(tmp_path, monkeypatch):
    root = tmp_path / "smoke"
    build_smoke_inputs(root)
    trajectories = tmp_path / "traces.jsonl"
    monkeypatch.setattr(registry, "_environment_registry", registry._environment_registry.copy())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eeg-evaluate",
            "--training_config",
            str(root / "trusted/eval.yaml"),
            "--dataset",
            str(root / "trusted/smoke.jsonl"),
            "--context_fields",
            "task_id",
            "--answer_field",
            "verifier_spec",
            "--id_field",
            "task_id",
            "--model",
            "mock",
            "--api_key",
            "mock",
            "--num_examples",
            "1",
            "--max_workers",
            "1",
            "--save_trajectories",
            str(trajectories),
        ],
    )
    requests = []

    async def complete(_client, **request):
        requests.append(request)
        message = {"role": "assistant", "content": "Finished"}
        reason = "stop"
        if len(requests) == 1:
            case = load_public_case(root / "public", "alpha_forward")
            message = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "inspect",
                        "type": "function",
                        "function": {
                            "name": "inspect_recording",
                            "arguments": json.dumps({"recording_handle": case.recording_handle}),
                        },
                    }
                ],
            }
            reason = "tool_calls"
        return SimpleNamespace(
            model_dump=lambda: {
                "choices": [{"message": message, "finish_reason": reason}],
                "usage": {"completion_tokens": 50},
            }
        )

    monkeypatch.setattr(eval_runner, "chat_completion", complete)
    evaluate()
    meta, episode = map(json.loads, trajectories.read_text().splitlines())
    assert [request["max_tokens"] for request in requests] == [1024, 1024]
    assert requests[1]["messages"][-1]["name"] == "inspect_recording"
    assert meta["rollout"]["max_episode_tokens"] == 4096
    assert episode["stats"]["completion_tokens"] == 100
    assert not episode["truncated"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
