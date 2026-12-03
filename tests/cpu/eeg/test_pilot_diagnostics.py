import json

import pytest

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import AnalysisPlan, VerifierSpec
from projects.eeg.fixtures.spectral import build_spectral_fixture
from projects.eeg.halo.diagnostics import diagnose_episode, require_matched_runs, summarize_minimum_pairs


@pytest.fixture
def case_and_plan(tmp_path):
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
    return case, plan


def _exchange(name, arguments, result):
    return [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call", "function": {"name": name, "arguments": json.dumps(arguments)}},
            ],
        },
        {"role": "tool", "name": name, "tool_call_id": "call", "content": json.dumps(result)},
    ]


def test_diagnostics_separate_plan_arithmetic_and_submission(case_and_plan):
    case, plan = case_and_plan
    first = plan.model_copy(update={"minimum_count": 40})
    accepted = plan.model_copy(update={"apply_supplied_flags": False})
    messages = [
        *_exchange("commit_plan", {"plan": first.model_dump()}, "invalid minimum"),
        *_exchange("commit_plan", {"plan": accepted.model_dump()}, {"plan_id": "p"}),
        *_exchange(
            "compute_spectrum", {}, {"receipt_id": "r", "condition_values": {"eyes_closed": 200, "eyes_open": 50}}
        ),
        *_exchange(
            "submit_result",
            {"submission": {"receipt_id": "r", "status": "ok", "contrast_value": 10, "direction": "first_higher"}},
            {"recorded": True},
        ),
    ]
    result = diagnose_episode(messages, case, plan, "v2")
    assert result["first_plan_mismatches"] == ["minimum_count"]
    assert result["committed_plan_mismatches"] == []
    assert result["required_minimum_count"] == 10
    assert result["first_plan_minimum_count"] == 40
    assert result["committed_plan_minimum_count"] == 10
    assert result["submission_attempted"]
    assert result["submission_recorded"]
    assert result["contrast_within_tolerance"] is False
    assert result["direction_correct"] is True


def test_arithmetic_excludes_a_recorded_submission_under_the_wrong_plan(case_and_plan):
    case, plan = case_and_plan
    attempted = plan.model_copy(update={"contrast": list(reversed(plan.contrast))})
    messages = [
        *_exchange("commit_plan", {"plan": attempted.model_dump()}, {"plan_id": "p"}),
        *_exchange(
            "compute_spectrum", {}, {"receipt_id": "r", "condition_values": {"eyes_closed": 200, "eyes_open": 50}}
        ),
        *_exchange("submit_result", {"submission": {"receipt_id": "r", "status": "ok"}}, {"recorded": True}),
    ]
    result = diagnose_episode(messages, case, plan, "v2")
    assert result["committed_plan_mismatches"] == ["contrast"]
    assert result["submission_recorded"]
    assert result["contrast_within_tolerance"] is None
    assert result["direction_correct"] is None


def test_rejected_submit_is_an_attempt_without_a_recorded_submission(case_and_plan):
    case, plan = case_and_plan
    result = diagnose_episode(_exchange("submit_result", {}, "invalid arguments"), case, plan, "v1")
    assert result["submission_attempted"] and not result["submission_recorded"]
    assert result["first_plan_mismatches"] is None


def test_v4_diagnostics_compare_normalized_counts(case_and_plan):
    case, plan = case_and_plan
    fields = plan.model_dump(exclude={"minimum_count"})
    messages = [
        *_exchange("commit_plan", {"plan": fields | {"minimum": {"amount": 40, "unit": "windows"}}}, "invalid"),
        *_exchange("commit_plan", {"plan": fields | {"minimum": {"amount": 20, "unit": "seconds"}}}, {"plan_id": "p"}),
    ]
    result = diagnose_episode(messages, case, plan, "v4")
    assert result["first_plan_mismatches"] == ["minimum_count"]
    assert result["first_plan_minimum_count"] == 40
    assert result["committed_plan_mismatches"] == []
    assert result["committed_plan_minimum_count"] == 10


@pytest.mark.parametrize(("minimum", "observed"), [(20, 20), ("20", None), (True, None)])
def test_minimum_observation_survives_an_unrelated_plan_error(case_and_plan, minimum, observed):
    case, plan = case_and_plan
    invalid = plan.model_dump() | {"contrast": [], "minimum_count": minimum}
    messages = _exchange("commit_plan", {"plan": invalid}, "invalid contrast")
    result = diagnose_episode(messages, case, plan, "v2")
    assert result["first_plan_mismatches"] is None
    assert result["first_plan_minimum_count"] == observed
    assert result["committed_plan_minimum_count"] is None


@pytest.mark.parametrize("change", ["signal", "sampler", "model"])
def test_paired_reports_require_the_same_input_identity_and_sampler(change):
    v1 = {"contract_version": "v1", "dataset_sha256": "x", "inputs": [{"task_id": "t", "signal_sha256": "s"}]}
    v2 = v1 | {"contract_version": "v2"}
    prior = {"model": "eeg-policy", "max_turns": 10, "num_samples": 1, "rollout": {"top_p": 0.95}}
    current = prior.copy()
    require_matched_runs(v1, v2, prior, current)
    if change == "signal":
        v2["inputs"] = [{"task_id": "t", "signal_sha256": "different"}]
    elif change == "sampler":
        current["rollout"] = {"top_p": 0.9}
    else:
        current["model"] = "different-model"
    with pytest.raises(ValueError, match="matched"):
        require_matched_runs(v1, v2, prior, current)


def test_minimum_pairs_keep_wording_accuracy_separate_from_solving(case_and_plan):
    case, short = case_and_plan
    long = short.model_copy(update={"minimum_count": 20})
    task_ids = ["seconds", "windows", "longer"]
    plans = dict(zip(task_ids, [short, short, long], strict=True))
    outcomes = dict(zip(task_ids, ["answerable", "answerable", "insufficient_clean_windows"], strict=True))
    freeze = {
        "inputs": [{"task_id": task, "case_sha256": task, "signal_sha256": case.input_digest} for task in task_ids]
    }
    collection = {
        "tasks": [
            {"task_id": task, "split": "development", "lineage_id": "common", "intended_outcome": outcomes[task]}
            for task in task_ids
        ]
    }
    dataset = "\n".join(
        json.dumps(
            {
                "task_id": task,
                "verifier_spec": VerifierSpec(
                    task_id=task, input_digest=case.input_digest, registry_version="eeg_v0", required_plan=plans[task]
                ).model_dump_json(),
            }
        )
        for task in task_ids
    ).encode()
    pairs = [
        {
            "pair_id": kind,
            "kind": kind,
            "relation": relation,
            "task_ids": ["seconds", other],
            "input_digest": case.input_digest,
            "case_sha256": {task: task for task in task_ids},
            "required_plans": {task: plans[task].model_dump() for task in task_ids},
            "expected_outcomes": outcomes,
        }
        for kind, relation, other in (
            ("equiv_min10", "same_plan_same_outcome", "windows"),
            ("step_seconds", "minimum_only_outcome_changes", "longer"),
        )
    ]
    native = [
        {
            "task_id": task,
            "first_plan_minimum_count": count,
            "committed_plan_minimum_count": 10 if index == 0 else None,
            "success": index == 0,
        }
        for index, (task, count) in enumerate(zip(task_ids, [10, 10, None], strict=True))
    ]
    scripted = [{"task_id": task, "success": True} for task in task_ids]
    result = summarize_minimum_pairs(pairs, freeze, dataset, collection, native, scripted)
    equivalent = result["same_plan_same_outcome"]
    assert equivalent["both_first_plan_minimum_correct"] == 1
    assert equivalent["both_native_solved"] == 0
    assert equivalent["both_scripted_solved"] == 1
    assert equivalent["details"][0]["first_plan_minimum_counts"] == [10, 10]
    assert equivalent["details"][0]["committed_plan_minimum_counts"] == [10, None]
    assert result["minimum_only_outcome_changes"]["details"][0]["first_plan_minimum_correct"] == [True, None]

    changed = dict(pairs[1], relation="minimum_only_outcome_same")
    with pytest.raises(ValueError, match="pair relation differs"):
        summarize_minimum_pairs([pairs[0], changed], freeze, dataset, collection, native, scripted)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
