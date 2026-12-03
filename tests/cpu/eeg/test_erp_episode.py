"""Check the production ERP tool flow and independent replay on saved signals."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from projects.eeg.contracts.loading import load_public_case, load_signal
from projects.eeg.contracts.records import AnalysisPlan, CaseSpec, Event, PublicCase, Submission, VerifierSpec
from projects.eeg.environment.episode import ERPEpisode
from projects.eeg.evaluation.analytic import build_erp_recording
from projects.eeg.generation.cases import generate_case
from projects.eeg.halo.reconcile import reconcile_case
from projects.eeg.halo.smoke_inputs import build_evaluation_config
from projects.eeg.reference.adapter import reference_result

ERP_FIXTURES = Path(__file__).resolve().parents[3] / "projects/eeg/fixtures/erp_cases.json"


def _write_analytic(root, recording, *, minimum=20):
    directory = root / "erp"
    directory.mkdir()
    signal = directory / "signal.npy"
    np.save(signal, recording.data, allow_pickle=False)
    case = PublicCase(
        schema_version="eeg_v0",
        registry_version="eeg_v0",
        task_id="erp",
        family="erp_mean_contrast",
        goal="Report target minus standard using the default ERP ROI and minimum.",
        recording_handle="recording-erp",
        input_digest=hashlib.sha256(signal.read_bytes()).hexdigest(),
        shape=list(recording.data.shape),
        sampling_rate=250,
        units="V",
        reference=recording.reference,
        channel_names=list(recording.ch_names),
        channel_types=list(recording.ch_types),
        condition_map=recording.condition_map,
        events=[Event(event_id=key, sample=sample, code=code) for key, sample, code in recording.events],
    )
    (directory / "case.json").write_text(case.model_dump_json())
    plan = AnalysisPlan(
        protocol_id="erp_mean_v0",
        roi_profile="centroparietal3",
        minimum_count=minimum,
        contrast=["target", "standard"],
        apply_supplied_flags=True,
        condition_map=recording.condition_map,
    )
    verifier = VerifierSpec(
        task_id=case.task_id,
        registry_version=case.registry_version,
        input_digest=case.input_digest,
        required_plan=plan,
    )
    return case, verifier


def _execute(root, case, plan):
    state = ERPEpisode(root, case)
    qc = state.summarize_qc(case.recording_handle, plan.roi_profile, plan.apply_supplied_flags)
    assert "condition_values" not in qc and "contrast_value" not in qc
    if qc["abstention_reason"]:
        measurement = {"abstention_reason": qc["abstention_reason"], "receipt_id": qc["qc_id"]}
    else:
        bound = state.commit_tool_plan(case.recording_handle, qc["qc_id"], plan.model_dump(mode="json"))
        measurement = state.compute_erp(bound["plan_id"])
    return state, qc, measurement


def _submission(state, measurement):
    reason = measurement["abstention_reason"]
    return Submission(
        task_id=state.case.task_id,
        plan_id=state.plan_id,
        status="abstain" if reason else "ok",
        condition_labels=[] if reason else measurement["condition_labels"],
        **{
            name: measurement.get(name)
            for name in (
                "receipt_id",
                "condition_values",
                "condition_unit",
                "contrast_value",
                "contrast_unit",
                "direction",
            )
        },
        abstention_reason=reason,
    )


def test_erp_tool_uses_half_open_baseline_and_measurement_and_grades(tmp_path):
    rec = build_erp_recording({"S1": 5.0, "S2": 2.0}, condition_map={"S1": "target", "S2": "standard"})
    for _, sample, code in rec.events:
        if code == "S1":
            rec.data[:, sample] += 20e-6
            rec.data[:, sample + 125] += 20e-6
    rec = replace(rec, events=(*rec.events, ("incomplete", 10, "S1"), ("ignored", 30, "foreign")))
    case, verifier = _write_analytic(tmp_path, rec)
    plan = verifier.required_plan
    state, _, result = _execute(tmp_path, case, plan)
    with pytest.raises(ValueError, match="unknown or uncommitted plan"):
        state.compute_erp("other-plan")
    assert result["condition_labels"] == ["target", "standard"]
    assert result["condition_values"] == pytest.approx({"target": 5.0, "standard": 2.0}, abs=1e-9)
    assert result["contrast_value"] == pytest.approx(3.0, abs=1e-9)
    assert result["candidate_counts"] == {"target": 31, "standard": 30}
    assert result["accepted_counts"] == {"target": 30, "standard": 30}
    assert result["condition_unit"] == result["contrast_unit"] == "uV"
    assert state.submit_result(_submission(state, result)) == {"recorded": True}
    assert state.grade(verifier).success


@pytest.mark.parametrize(
    "field,bad", [("contrast_unit", "dB"), ("contrast_value", 3.002), ("condition_labels", ["standard", "target"])]
)
def test_erp_grader_rejects_wrong_unit_value_and_order(tmp_path, field, bad):
    rec = build_erp_recording({"S1": 5.0, "S2": 2.0}, condition_map={"S1": "target", "S2": "standard"})
    case, verifier = _write_analytic(tmp_path, rec)
    state, _, result = _execute(tmp_path, case, verifier.required_plan)
    state.submit_result(_submission(state, result).model_copy(update={field: bad}))
    assert state.grade(verifier).reason == "invalid_result"


@pytest.mark.parametrize("raw", json.loads(ERP_FIXTURES.read_bytes()), ids=lambda row: row["task_id"])
def test_erp_curated_tools_and_grade_agree_with_independent_reference(tmp_path, raw):
    bundle = generate_case(CaseSpec.model_validate(raw), tmp_path)
    public_root = tmp_path / "public"
    case = load_public_case(public_root, raw["task_id"])
    verifier = VerifierSpec.model_validate_json(Path(bundle.verifier_ref).read_bytes())
    plan = verifier.required_plan
    ref = reference_result(case, load_signal(public_root, case), plan)
    state, qc, result = _execute(public_root, case, plan)
    assert result["abstention_reason"] == ref["reason"]
    if "eligible_channels" in ref:
        assert qc["eligible_channels"] == ref["eligible_channels"]
        assert qc["excluded_channels"] == ref["excluded_channels"]
    if "conditions" in ref:
        for label, evidence in ref["conditions"].items():
            assert result["candidate_counts"][label] == evidence["n_candidates"]
            assert result["accepted_counts"][label] == evidence["n_accepted"]
    if ref["status"] == "ok":
        assert result["condition_values"] == pytest.approx(ref["condition_values"], abs=1e-9)
        assert result["contrast_value"] == pytest.approx(ref["contrast_value"], abs=1e-9)
        assert result["direction"] == ref["direction"]
    state.submit_result(_submission(state, result))
    assert state.grade(verifier).success
    assert reconcile_case(public_root, case, verifier) == []


def test_native_erp_dispatch_and_score(tmp_path):
    pytest.importorskip("torch")
    native = pytest.importorskip("projects.eeg.environment.native")
    rec = build_erp_recording({"S1": 5.0, "S2": 2.0}, condition_map={"S1": "target", "S2": "standard"})
    case, verifier = _write_analytic(tmp_path, rec)
    config = build_evaluation_config(tmp_path, contract_version="erp-v0")
    assert config["environment_type"] == "eeg_erp"
    env = native.build_erp_environment(config["environment_kwargs"])
    ids, steps = env.reset([case.goal], [{"task_id": case.task_id, "answer": verifier.model_dump_json()}])

    def call(name, arguments):
        context = {
            "tool_calls": [
                {
                    "id": name,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ]
        }
        step = env.step(ids, [""], [context])[0]
        return step, json.loads(step.observation[-1]["content"])

    try:
        assert "required_plan" not in json.dumps(steps[0].observation)
        schema_names = [tool["function"]["name"] for tool in env.registry.to_openai_tools()]
        assert "compute_erp" in schema_names and "compute_spectrum" not in schema_names
        public_handle = {"recording_handle": case.recording_handle}
        _, inspected = call("inspect_recording", public_handle)
        assert inspected == case.model_dump(mode="json")
        _, qc = call("summarize_qc", {**public_handle, "roi_profile": "centroparietal3", "apply_supplied_flags": True})
        _, committed = call(
            "commit_plan",
            {
                **public_handle,
                "qc_id": qc["qc_id"],
                "plan": verifier.required_plan.model_dump(mode="json"),
            },
        )
        plan_id = committed["plan_id"]
        _, measured = call("compute_erp", {"plan_id": plan_id})
        assert measured["contrast_value"] == pytest.approx(3.0, abs=1e-9)
        result = {
            field: measured[field]
            for field in (
                "receipt_id",
                "condition_labels",
                "condition_values",
                "condition_unit",
                "contrast_value",
                "contrast_unit",
                "direction",
                "abstention_reason",
            )
        }
        step, recorded = call(
            "submit_result",
            {
                "submission": {
                    **result,
                    "task_id": case.task_id,
                    "plan_id": plan_id,
                    "status": "ok",
                }
            },
        )
        assert recorded == {"recorded": True}
        assert step.done and step.trajectory.total_reward == 1.0
        assert step.info["eeg_grade_reason"] == "accepted"
    finally:
        env.cleanup(ids)
        env.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
