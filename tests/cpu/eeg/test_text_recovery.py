"""JSON recovery never repairs supplied evidence or selects a turn using its grade."""

import json

import pytest

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import VerifierSpec
from projects.eeg.environment.episode import SpectralEpisode
from projects.eeg.evaluation.text_recovery import first_response, score, submit_text
from projects.eeg.halo.smoke_inputs import build_smoke_inputs

pytestmark = pytest.mark.cpu


@pytest.fixture
def trace(tmp_path):
    root = tmp_path / "data"
    build_smoke_inputs(root)
    item = json.loads((root / "trusted/smoke.jsonl").read_text().splitlines()[0])
    case = load_public_case(root / "public", item["task_id"])
    ep = SpectralEpisode(root / "public", case, contract_version="v4")
    plan = VerifierSpec.model_validate_json(item["verifier_spec"]).required_plan
    messages = []

    def call(name, args, handler):
        result = handler(**args)
        action = {"id": name, "function": {"name": name, "arguments": json.dumps(args)}}
        messages.append({"role": "assistant", "tool_calls": [action]})
        messages.append({"role": "tool", "tool_call_id": name, "content": json.dumps(result)})
        return result

    qc = call(
        "summarize_qc",
        {"recording_handle": case.recording_handle, "roi_profile": plan.roi_profile, "apply_supplied_flags": True},
        ep.summarize_qc,
    )
    request = plan.model_dump(exclude={"minimum_count"}) | {"minimum": {"amount": 20, "unit": "seconds"}}
    call(
        "commit_plan",
        {"recording_handle": case.recording_handle, "qc_id": qc["qc_id"], "plan": request},
        ep.commit_tool_plan,
    )
    values = call("compute_spectrum", {"plan_id": ep.plan_id}, ep.compute_spectrum)
    payload = {
        key: values[key]
        for key in ("receipt_id", "condition_values", "condition_unit", "contrast_value", "contrast_unit", "direction")
    } | {"condition_labels": plan.contrast}
    return root / "public", item, ep, messages, payload


def test_context_preserves_ids_and_supplied_values(trace):
    _, item, ep, _, payload = trace
    assert not submit_text(ep, payload, {}, context=False)
    for field in ("task_id", "plan_id", "receipt_id"):
        assert not submit_text(ep, payload | {field: "stale"}, {}, context=True)
    assert submit_text(ep, payload, {}, context=True)
    assert ep.grade(VerifierSpec.model_validate_json(item["verifier_spec"])).success


@pytest.mark.parametrize("correct", [False, True])
def test_replay_remaps_receipts_and_terminates_on_wrong_answer(trace, correct):
    public, item, ep, messages, payload = trace
    payload.update(task_id=ep.case.task_id, plan_id=ep.plan_id, status="ok", abstention_reason=None)
    if not correct:
        payload["contrast_value"] += 50
    messages.append({"role": "assistant", "content": json.dumps(payload)})
    result = score(
        public,
        item,
        {"id": item["task_id"], "messages": messages, "success": not correct, "info": {"eeg_submission_nudged": True}},
    )
    assert result["native"] is not correct
    for policy in ("context", "verbatim"):
        assert result[policy + "_recorded"]
        assert result[policy + "_fallback"] is correct
        assert result[policy + "_gained"] is correct
        assert result[policy + "_lost"] is not correct


@pytest.mark.parametrize("content", ['{"id":1,"id":2}', "answer {}", "[]", "null"])
def test_first_turn_only(content):
    messages = [
        {"role": "assistant", "content": content},
        {"role": "user", "content": "retry"},
        {"role": "assistant", "content": "{}"},
    ]
    assert first_response(messages) == ([], None)


def test_abstention_requires_reason_and_cannot_override_valid_measurement(trace):
    _, item, ep, _, payload = trace
    obj = {"status": "abstain", "receipt_id": payload["receipt_id"]}
    assert not submit_text(ep, obj, {}, context=True)
    assert submit_text(ep, obj | {"abstention_reason": "insufficient_clean_windows"}, {}, context=True)
    assert not ep.grade(VerifierSpec.model_validate_json(item["verifier_spec"])).success


def test_unrecordable_text_keeps_original_reminder_and_checks_prefix(trace):
    public, item, ep, messages, payload = trace
    messages.append({"role": "assistant", "content": json.dumps(payload | {"receipt_id": "stale"})})
    row = {"id": ep.case.task_id, "messages": messages, "success": True, "info": {"eeg_submission_nudged": True}}
    result = score(public, item, row)
    assert not result["context_recorded"]
    assert not result["context_direct"]
    assert result["context_fallback"]
    reply = messages[-2]
    reply["content"] = json.dumps(json.loads(reply["content"]) | {"contrast_value": -999.0})
    with pytest.raises(ValueError, match="Tool replay disagrees"):
        score(public, item, row)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
