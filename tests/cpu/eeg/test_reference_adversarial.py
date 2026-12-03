"""Adversarial submissions against the spectral episode and grader: zero false accepts, full true accepts.

Skips until the production modules are integrated on this branch.
"""

import math
from typing import get_args

import numpy as np
import pytest
from pydantic import ValidationError

from projects.eeg.contracts.loading import load_signal
from projects.eeg.contracts.records import ConditionEvidence, Submission, VerifierSpec
from projects.eeg.evaluation.adversarial import (
    build_adversarial_submissions,
    build_correct_submission,
    build_plan_mutations,
)
from projects.eeg.evaluation.cases import boundary_alpha_cases, random_alpha_case, write_public_case
from projects.eeg.reference.adapter import reference_evidence, reference_result

episode_module = pytest.importorskip(
    "projects.eeg.environment.episode", reason="production episode not integrated yet"
)
replay = pytest.importorskip("projects.eeg.grading.replay", reason="production grader not integrated yet")
spectral_tools = pytest.importorskip(
    "projects.eeg.contracts.spectral_tools", reason="production tool contract not integrated yet"
)

N_RANDOM = 40
CORE_MUTATIONS = {
    "values_in_V2",
    "values_in_nV2",
    "values_as_uV_amplitude",
    "condition_unit_label",
    "contrast_unit_label",
    "labels_swapped_values_in_place",
    "order_reversed_consistently",
    "contrast_sign_flipped",
    "contrast_20log10",
    "contrast_per_window_log_mean",
    "ok_when_reference_abstains",
    "abstention_with_values",
    "status_ok_with_abstention_fields",
}
QC_ABSTENTIONS = {"insufficient_metadata", "insufficient_roi_channels"}
QC_FIELDS_MUTATIONS = {"unrequested_roi", "supplied_flags_flipped"}


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    root = tmp_path_factory.mktemp("adversarial")
    rng = np.random.default_rng(7)
    drawn = {f"rand{k:03d}": random_alpha_case(rng) for k in range(N_RANDOM)}
    drawn.update(boundary_alpha_cases())
    items = [
        (write_public_case(root, name, rec, "alpha_compare", "audit"), rec, plan)
        for name, (rec, plan) in drawn.items()
    ]
    return root, items


@pytest.fixture(params=get_args(spectral_tools.SpectralContractVersion))
def version(request):
    return request.param


def _verifier(case, plan):
    return VerifierSpec(
        task_id=case.task_id,
        input_digest=case.input_digest,
        registry_version=case.registry_version,
        required_plan=plan,
    )


def _open(root, case, plan, version):
    """Run QC and, when it passes, commit and compute; return (episode, plan_id, receipt_id)."""
    episode = episode_module.SpectralEpisode(root, case, contract_version=version)
    qc = episode.summarize_qc(case.recording_handle, plan.roi_profile, plan.apply_supplied_flags)
    if qc["abstention_reason"] is not None:
        return episode, None, qc["qc_id"]
    plan_id = episode.commit_plan(case.recording_handle, qc["qc_id"], plan)["plan_id"]
    return episode, plan_id, episode.compute_spectrum(plan_id)["receipt_id"]


def _grade(root, case, plan, verifier, submission_for, version):
    """Reward for one episode run with the given plan; a refused tool call or submission earns 0."""
    try:
        episode, plan_id, receipt_id = _open(root, case, plan, version)
        episode.submit_result(submission_for(plan_id, receipt_id))
    except ValueError:
        return 0
    return episode.grade(verifier).reward


def _correct(root, case, plan):
    """Builder of the submission a correct policy makes after running plan; evaluated only once submitted."""

    def submit(plan_id, receipt_id):
        result = reference_result(case, load_signal(root, case), plan)
        return build_correct_submission(result, case.task_id, plan_id, receipt_id)

    return submit


def test_correct_submissions_are_accepted(cases, version):
    root, items = cases
    rejected = [
        case.task_id
        for case, _, plan in items
        if _grade(root, case, plan, _verifier(case, plan), _correct(root, case, plan), version) != 1
    ]
    assert rejected == []


def test_submission_mutations_are_never_accepted(cases, version):
    root, items = cases
    false_accepts, seen = [], set()
    for case, rec, plan in items:
        result = reference_result(case, load_signal(root, case), plan)
        correct = build_correct_submission(result, case.task_id, None, "placeholder")
        for name in build_adversarial_submissions(correct, result, rec):
            seen.add(name)

            def submit(plan_id, receipt_id, name=name):
                right = build_correct_submission(result, case.task_id, plan_id, receipt_id)
                return build_adversarial_submissions(right, result, rec)[name]

            if _grade(root, case, plan, _verifier(case, plan), submit, version):
                false_accepts.append((case.task_id, name))
    assert false_accepts == []
    assert seen >= CORE_MUTATIONS


def test_plan_mutations_are_never_accepted(cases, version):
    root, items = cases
    false_accepts, tested = [], 0
    for case, _, plan in items:
        verifier = _verifier(case, plan)
        reason = reference_result(case, load_signal(root, case), plan)["reason"]
        for name, wrong in build_plan_mutations(case, plan).items():
            if reason in QC_ABSTENTIONS and name not in QC_FIELDS_MUTATIONS:
                continue  # never committed, so the abstention from QC is still the right answer
            tested += 1
            if _grade(root, case, wrong, verifier, _correct(root, case, wrong), version):
                false_accepts.append((case.task_id, name))
    assert false_accepts == []
    assert tested > 3 * len(items)


def test_moot_flag_choice_is_accepted_from_v1_on(cases, version):
    """Without supplied flags either setting yields the same evidence; v1 and later accept both, v0 only the required one."""
    root, items = cases
    unflagged = [(c, p) for c, _, p in items if not (c.bad_channels or c.bad_spans)]
    rewards = {
        case.task_id: _grade(root, case, flipped, _verifier(case, plan), _correct(root, case, flipped), version)
        for case, plan in unflagged
        for flipped in [plan.model_copy(update={"apply_supplied_flags": not plan.apply_supplied_flags})]
    }
    assert len(rewards) >= 10
    assert set(rewards.values()) == {0 if version == "v0" else 1}


def test_moot_flag_choice_does_not_excuse_another_wrong_field(cases, version):
    """The flag allowance must not let a flipped flag carry any other plan error through, in any version."""
    root, items = cases
    false_accepts, tested = [], 0
    for case, _, plan in items:
        if case.bad_channels or case.bad_spans:
            continue
        verifier = _verifier(case, plan)
        reason = reference_result(case, load_signal(root, case), plan)["reason"]
        for name, wrong in build_plan_mutations(case, plan).items():
            if reason in QC_ABSTENTIONS and name not in QC_FIELDS_MUTATIONS:
                continue
            both = wrong.model_copy(update={"apply_supplied_flags": not wrong.apply_supplied_flags})
            tested += 1
            if _grade(root, case, both, verifier, _correct(root, case, both), version):
                false_accepts.append((case.task_id, name))
    assert false_accepts == []
    assert tested >= 30


def test_foreign_receipts_and_identities_are_refused(cases, version):
    root, items = cases
    ok = [(c, p) for c, _, p in items if reference_result(c, load_signal(root, c), p)["status"] == "ok"]
    (case, plan), (other, other_plan) = ok[0], ok[1]
    _, other_plan_id, other_receipt = _open(root, other, other_plan, version)
    build = _correct(root, case, plan)
    forgeries = {
        "receipt_from_other_task": lambda plan_id, receipt_id: build(plan_id, other_receipt),
        "plan_id_from_other_task": lambda plan_id, receipt_id: build(other_plan_id, receipt_id),
        "task_id_of_other_task": lambda plan_id, receipt_id: build(plan_id, receipt_id).model_copy(
            update={"task_id": other.task_id}
        ),
        "qc_receipt_for_ok_result": lambda plan_id, receipt_id: build(None, receipt_id),
    }
    verifier = _verifier(case, plan)
    rewards = {name: _grade(root, case, plan, verifier, forge, version) for name, forge in forgeries.items()}
    assert rewards == dict.fromkeys(forgeries, 0)


def test_plan_cannot_change_after_compute(cases, version):
    root, items = cases
    case, _, plan = next(i for i in items if i[0].task_id == "thresholds")
    episode = episode_module.SpectralEpisode(root, case, contract_version=version)
    qc_id = episode.summarize_qc(case.recording_handle, plan.roi_profile, plan.apply_supplied_flags)["qc_id"]
    plan_id = episode.commit_plan(case.recording_handle, qc_id, plan)["plan_id"]
    assert episode.compute_spectrum(plan_id)["condition_values"] is not None
    with pytest.raises(ValueError):
        episode.commit_plan(case.recording_handle, qc_id, plan.model_copy(update={"minimum_count": 20}))
    with pytest.raises(ValueError):
        episode.summarize_qc(case.recording_handle, "occipital2", plan.apply_supplied_flags)


def test_missing_submission_earns_nothing(cases, version):
    root, items = cases
    case, _, plan = items[0]
    episode, _, _ = _open(root, case, plan, version)
    assert episode.grade(_verifier(case, plan)).reward == 0


def _forge_conditions(evidence, change):
    label, cond = next(iter(evidence.conditions.items()))
    forged = ConditionEvidence.model_validate({**cond.model_dump(), **change(cond)})
    return evidence.model_copy(update={"conditions": {**evidence.conditions, label: forged}})


def test_forged_evidence_is_rejected_by_replay(cases, version):
    root, items = cases
    case, _, plan = next(i for i in items if i[0].task_id == "thresholds")
    signal = load_signal(root, case)
    evidence, _ = reference_evidence(case, signal, plan, "p", "r")
    submission = build_correct_submission(reference_result(case, signal, plan), case.task_id, "p", "r")
    verifier = _verifier(case, plan)
    assert (
        replay.grade_submission(root, case, verifier, plan, submission, evidence, contract_version=version).reward == 1
    )
    forgeries = {
        "accepted_padded": _forge_conditions(evidence, lambda c: {"accepted_ids": [*c.accepted_ids, "0:500"]}),
        "accepted_reordered": _forge_conditions(evidence, lambda c: {"accepted_ids": c.accepted_ids[::-1]}),
        "rejection_dropped": _forge_conditions(
            evidence, lambda c: {"rejected": {}, "accepted_ids": sorted([*c.accepted_ids, *c.rejected])}
        ),
        "channel_dropped": evidence.model_copy(update={"eligible_channels": evidence.eligible_channels[:-1]}),
        "abstention_added": evidence.model_copy(update={"abstention_reason": "insufficient_clean_windows"}),
    }
    rewards = {
        name: replay.grade_submission(root, case, verifier, plan, submission, forged, contract_version=version).reward
        for name, forged in forgeries.items()
    }
    assert rewards == dict.fromkeys(forgeries, 0)


@pytest.mark.parametrize(
    "change",
    [{"contrast_value": math.nan}, {"contrast_value": math.inf}, {"confidence": 0.9}, {"condition_unit": "V2"}],
)
def test_schema_rejects_nonfinite_unknown_and_unlisted_values(change):
    base = {
        "task_id": "t",
        "plan_id": "p",
        "status": "ok",
        "condition_labels": ["eyes_closed", "eyes_open"],
        "condition_values": {"eyes_closed": 2.0, "eyes_open": 1.0},
        "condition_unit": "uV2",
        "contrast_value": 3.0103,
        "contrast_unit": "dB",
        "direction": "first_higher",
        "abstention_reason": None,
        "receipt_id": "r",
    }
    Submission.model_validate(base)
    with pytest.raises(ValidationError):
        Submission.model_validate({**base, **change})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
