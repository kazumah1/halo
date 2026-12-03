import math

import pytest

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import AnalysisPlan, Submission, VerifierSpec
from projects.eeg.fixtures.spectral import build_spectral_fixture
from projects.eeg.grading.replay import grade_submission, replay_alpha


@pytest.mark.parametrize("mutation", [None, "units", "direction", "receipt", "value", "roi"])
def test_analytical_alpha_grading(tmp_path, mutation):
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
    expected = {
        "task_id": case.task_id,
        "plan_id": "p",
        "status": "ok",
        "condition_labels": plan.contrast,
        "condition_values": {"eyes_closed": 200.0, "eyes_open": 50.0},
        "condition_unit": "uV2",
        "contrast_value": 10 * math.log10(4),
        "contrast_unit": "dB",
        "direction": "first_higher",
        "abstention_reason": None,
        "receipt_id": "r",
    }
    changes = {
        "units": {"condition_unit": "uV"},
        "direction": {"direction": "second_higher"},
        "receipt": {"receipt_id": "unknown"},
        "value": {"contrast_value": 4.0},
    }
    committed = plan.model_copy(update={"roi_profile": "occipital2"}) if mutation == "roi" else plan
    evidence, _ = replay_alpha(tmp_path, case, committed, "p", "r")
    report = Submission.model_validate(expected | changes.get(mutation, {}))
    grade = grade_submission(tmp_path, case, verifier, committed, report, evidence)
    assert grade.success is (mutation is None)
    assert grade.reward == int(mutation is None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
