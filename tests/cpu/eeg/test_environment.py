import math

import pytest

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import AnalysisPlan, Span, Submission, VerifierSpec
from projects.eeg.environment.episode import SpectralEpisode
from projects.eeg.fixtures.spectral import build_spectral_fixture


@pytest.fixture
def pair(tmp_path):
    build_spectral_fixture(tmp_path)
    tasks = []
    for name, labels in (
        ("alpha_forward", ["eyes_closed", "eyes_open"]),
        ("alpha_reverse", ["eyes_open", "eyes_closed"]),
    ):
        case = load_public_case(tmp_path, name)
        plan = AnalysisPlan(
            protocol_id="alpha_welch_v0",
            roi_profile="posterior4",
            contrast=labels,
            condition_map=case.condition_map,
            minimum_count=10,
            apply_supplied_flags=True,
        )
        verifier = VerifierSpec(
            task_id=name, input_digest=case.input_digest, registry_version=case.registry_version, required_plan=plan
        )
        tasks.append((SpectralEpisode(tmp_path, case), plan, verifier))
    return tasks


def _commit(episode, plan):
    handle = episode.case.recording_handle
    qc = episode.summarize_qc(handle, plan.roi_profile, plan.apply_supplied_flags)
    return episode.commit_plan(handle, qc["qc_id"], plan)["plan_id"]


def _report(episode, plan, plan_id, receipt_id):
    return Submission(
        task_id=episode.case.task_id,
        plan_id=plan_id,
        status="ok",
        condition_labels=plan.contrast,
        condition_values={"eyes_open": 50.0, "eyes_closed": 200.0},
        condition_unit="uV2",
        contrast_value=10 * math.log10(4),
        contrast_unit="dB",
        direction="first_higher",
        abstention_reason=None,
        receipt_id=receipt_id,
    )


def test_interleaved_receipts_are_bound_to_episode_and_plan(pair):
    (first, plan, verifier), (second, reverse, _) = pair
    first_id = _commit(first, plan)
    second_id = _commit(second, reverse)
    first_measurement = first.compute_spectrum(first_id)
    second_measurement = second.compute_spectrum(second_id)
    assert first_measurement["condition_values"] == pytest.approx({"eyes_closed": 200.0, "eyes_open": 50.0})
    assert second_measurement["condition_values"] == pytest.approx(first_measurement["condition_values"])
    with pytest.raises(ValueError, match="receipt"):
        first.submit_result(_report(first, plan, first_id, second_measurement["receipt_id"]))
    assert first.grade(verifier).reward == 0
    first.submit_result(_report(first, plan, first_id, first_measurement["receipt_id"]))
    assert first.grade(verifier).reward == 1


def test_outcomes_require_irrevocable_plan(pair):
    episode, plan, _ = pair[0]
    with pytest.raises(ValueError, match="plan"):
        episode.compute_spectrum("unknown")
    _commit(episode, plan)
    with pytest.raises(ValueError, match="committed"):
        _commit(episode, plan.model_copy(update={"roi_profile": "occipital2"}))


@pytest.mark.parametrize("contract_version", ["v0", "v1", "v2", "v3"])
def test_signed_contrast_is_versioned_and_uses_the_committed_order(pair, contract_version):
    for index, (source, plan, _) in enumerate(pair):
        episode = SpectralEpisode(source.root, source.case, contract_version=contract_version)
        with pytest.raises(ValueError, match="uncommitted"):
            episode.compute_spectrum("uncommitted")
        result = episode.compute_spectrum(_commit(episode, plan))
        assert result["abstention_reason"] is None
        if contract_version in {"v2", "v3"}:
            assert result["contrast_value"] == pytest.approx((-1) ** index * 10 * math.log10(4))
            assert result["contrast_unit"] == "dB"
            assert result["direction"] == ("second_higher" if index else "first_higher")
        else:
            assert not {"contrast_value", "contrast_unit", "direction"} & result.keys()


def _abstain(episode, receipt, reason):
    return Submission(
        task_id=episode.case.task_id,
        plan_id=episode.plan_id,
        status="abstain",
        condition_labels=[],
        condition_values=None,
        condition_unit=None,
        contrast_value=None,
        contrast_unit=None,
        direction=None,
        abstention_reason=reason,
        receipt_id=receipt,
    )


def test_metadata_abstention_requires_matching_qc_profile(pair):
    (source, _, verifier), _ = pair
    case = source.case.model_copy(update={"condition_map": None})
    for profile, reward in [("posterior4", 1), ("occipital2", 0)]:
        episode = SpectralEpisode(source.root, case)
        qc = episode.summarize_qc(case.recording_handle, profile, True)
        assert qc["abstention_reason"] == "insufficient_metadata"
        episode.submit_result(_abstain(episode, qc["qc_id"], "insufficient_metadata"))
        assert episode.grade(verifier).reward == reward


def test_bad_span_rejects_overlaps_without_rejecting_touching_window(pair):
    (source, plan, verifier), _ = pair
    case = source.case.model_copy(update={"bad_spans": [Span(start=0, end=500)]})
    episode = SpectralEpisode(source.root, case)
    measured = episode.compute_spectrum(_commit(episode, plan))
    assert measured["accepted_counts"] == {"eyes_closed": 9, "eyes_open": 10}
    assert measured["abstention_reason"] == "insufficient_clean_windows"
    episode.submit_result(_abstain(episode, measured["receipt_id"], "insufficient_clean_windows"))
    assert episode.grade(verifier).reward == 1


def test_v2_leaves_contrast_null_when_analysis_abstains(pair):
    (source, plan, verifier), _ = pair
    case = source.case.model_copy(update={"bad_spans": [Span(start=0, end=500)]})
    episode = SpectralEpisode(source.root, case, contract_version="v2")
    measurement = episode.compute_spectrum(_commit(episode, plan))
    assert measurement["abstention_reason"] == "insufficient_clean_windows"
    assert measurement["contrast_value"] is None
    assert measurement["contrast_unit"] is None
    assert measurement["direction"] is None
    episode.submit_result(_abstain(episode, measurement["receipt_id"], measurement["abstention_reason"]))
    assert episode.grade(verifier).reward == 1


@pytest.mark.parametrize("public_flags", [{}, {"bad_channels": ["P3"]}, {"bad_spans": [Span(start=0, end=500)]}])
@pytest.mark.parametrize("qc_abstention", [False, True])
def test_v1_and_v2_accept_equivalent_flag_setting_without_public_flags(pair, public_flags, qc_abstention):
    (source, plan, verifier), _ = pair
    case = source.case.model_copy(update=public_flags | ({"condition_map": None} if qc_abstention else {}))
    attempted = plan.model_copy(update={"apply_supplied_flags": False})
    for version in ("v0", "v1", "v2"):
        episode = SpectralEpisode(source.root, case, contract_version=version)
        if qc_abstention:
            qc = episode.summarize_qc(case.recording_handle, attempted.roi_profile, attempted.apply_supplied_flags)
            submission = _abstain(episode, qc["qc_id"], "insufficient_metadata")
        else:
            plan_id = _commit(episode, attempted)
            measurement = episode.compute_spectrum(plan_id)
            submission = _report(episode, attempted, plan_id, measurement["receipt_id"])
        episode.submit_result(submission)
        grade = episode.grade(verifier)
        accepted = version != "v0" and not public_flags
        rejected_reason = "incorrect_qc_profile" if qc_abstention else "incorrect_plan"
        assert grade.reason == ("accepted" if accepted else rejected_reason)


def test_v1_and_v2_commit_rejection_explains_only_public_constraints(pair):
    (source, plan, _), _ = pair
    invalid = plan.model_copy(
        update={
            "protocol_id": "erp_mean_v0",
            "minimum_count": 40,
            "contrast": ["eyes_open", "eyes_open"],
            "condition_map": {label: code for code, label in plan.condition_map.items()},
        }
    )
    for version in ("v0", "v1", "v2"):
        episode = SpectralEpisode(source.root, source.case, contract_version=version)
        handle = episode.case.recording_handle
        qc = episode.summarize_qc(handle, plan.roi_profile, plan.apply_supplied_flags)
        with pytest.raises(ValueError) as error:
            episode.commit_plan(handle, qc["qc_id"], invalid)
        if version != "v0":
            assert str(error.value) == (
                "protocol_id must be alpha_welch_v0. contrast must include eyes_open and eyes_closed. "
                "minimum_count must be one of [10, 20]. condition_map must match inspect_recording exactly."
            )
        else:
            assert str(error.value) == "plan is incompatible with the public protocol or recording metadata"
        # Both valid contrast orders and either registry minimum can reach the grader.
        revised = plan.model_copy(update={"minimum_count": 20, "contrast": list(reversed(plan.contrast))})
        assert episode.commit_plan(handle, qc["qc_id"], revised)["plan_id"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
