"""The trajectory audit reads each failure path of a served episode correctly and splits failures by cause."""

import json

import pytest

from projects.eeg.contracts.records import SpectralMinimum
from projects.eeg.evaluation.trajectory_audit import (
    ADDRESSABLE_CAUSES,
    CAUSES,
    cohort_summary,
    failure_bucket,
    literal_minimum,
    literal_window_count,
    minimum_error,
    primary_cause,
    stated_minimum,
    submission_error_kind,
)

from ._trajectory_support import (
    MEASURED,
    MINIMUM_REFUSAL,
    MINIMUM_REFUSAL_V3,
    MINIMUM_REFUSAL_V4,
    ODD_SECONDS_REFUSAL,
    REASON_REFUSAL_V3,
    RECEIPT_REFUSAL_V3,
    TASK,
    Episode,
    required_plan,
)


@pytest.mark.parametrize(
    ("goal", "expected"),
    [
        ("Require 20 clean seconds per condition.", ("seconds", 20, 10)),
        ("Require 40 seconds or more of clean data per condition.", ("seconds", 40, 20)),
        ("Each condition needs at least 40 s of clean data.", ("seconds", 40, 20)),
        ("Require >=40 s of clean data per condition.", ("seconds", 40, 20)),
        ("Each condition needs 40 s minimum of clean data.", ("seconds", 40, 20)),
        ("Each condition needs at least ten clean 2-second windows.", ("windows", 10, 10)),
        ("Each condition needs at least twenty clean 2-second windows.", ("windows", 20, 20)),
        ("Require 20 clean windows per condition.", ("windows", 20, 20)),
        ("Use the protocol's default minimum of clean data.", ("default", 10, 10)),
        (">=20 s clean per cond", ("seconds", 20, 10)),
        (">=40 s clean per cond", ("seconds", 40, 20)),
        ("40 s min each condition", ("seconds", 40, 20)),
        (">=10 clean 2-s win ea", ("windows", 10, 10)),
        (">=20 clean 2-s win ea", ("windows", 20, 20)),
        ("protocol default minimum", ("default", 10, 10)),
    ],
)
def test_stated_minimum_reads_every_archived_phrasing(goal, expected):
    assert stated_minimum(goal) == expected


@pytest.mark.parametrize(
    "goal", ["Compare alpha power.", "Require 10 clean windows or 20 clean seconds.", "Require 15 clean seconds."]
)
def test_stated_minimum_refuses_missing_ambiguous_or_odd(goal):
    with pytest.raises(ValueError):
        stated_minimum(goal)


@pytest.mark.parametrize(
    ("goal", "observed", "kind"),
    [
        ("Require 20 clean seconds per condition.", 10, None),
        ("Require 20 clean seconds per condition.", 20, "seconds_as_windows"),
        ("Require 40 clean seconds per condition.", 80, "seconds_multiplied"),
        ("Each condition needs at least ten clean 2-second windows.", 20, "windows_as_seconds"),
        ("Require 20 clean windows per condition.", 15, "other_minimum"),
    ],
)
def test_minimum_error_names_the_unit_confusion(goal, observed, kind):
    assert minimum_error(goal, observed) == kind


def test_seconds_read_as_windows_and_accepted_is_addressable():
    record = (
        Episode("Require 20 clean seconds per condition.")
        .commit(required_plan(20, apply_supplied_flags=False))
        .compute()
        .submit()
        .record(required_plan(10))
    )
    assert record["first_minimum_error"] == "seconds_as_windows"
    assert record["plan_field_errors"] == []  # the flag choice is moot without supplied flags
    assert (primary_cause(record), failure_bucket(record)) == ("minimum_unit_silently_accepted", "addressable")


def test_refused_minimum_then_text_is_abandoned_and_read_as_seconds():
    record = (
        Episode("Require 40 clean seconds per condition.")
        .commit(required_plan(80), MINIMUM_REFUSAL)
        .text("The valid options are only 10 or 20 clean seconds per condition.")
        .record(required_plan(20), reason="missing_submission_or_evidence")
    )
    assert (record["first_minimum_error"], record["recovery_attempts"], record["reads_minimum_as_seconds"]) == (
        "seconds_multiplied",
        0,
        True,
    )
    assert (primary_cause(record), failure_bucket(record)) == ("minimum_refused_then_abandoned", "addressable")


def test_refused_minimum_then_wrong_recommit():
    record = (
        Episode("Require 20 clean seconds per condition.")
        .commit(required_plan(40), MINIMUM_REFUSAL)
        .commit(required_plan(20))
        .compute()
        .submit()
        .record(required_plan(10))
    )
    assert (record["recovery_attempts"], record["accepted_minimum_error"]) == (1, "seconds_as_windows")
    assert primary_cause(record) == "minimum_refused_then_wrong_recommit"


def test_recovery_from_refused_plan_and_omitted_abstention_reason_solves():
    episode = Episode("Require 20 clean seconds per condition.").commit(required_plan(40), MINIMUM_REFUSAL)
    episode.commit(required_plan(10)).compute()
    missing = "Error: 1 validation error for Submission\nabstention_reason\n  Field required [type=missing]"
    episode.call(
        "submit_result",
        {"submission": {"task_id": TASK, "status": "ok", "receipt_id": MEASURED["receipt_id"]}},
        missing,
    )
    record = episode.submit().record(required_plan(10), solved=True)
    assert (record["accepted_plan_correct"], record["submit_errors"], record["submission_recorded"]) == (
        True,
        ["fields:abstention_reason"],
        True,
    )
    assert (primary_cause(record), failure_bucket(record)) == (None, None)
    summary = cohort_summary([record])
    assert summary["plan_rejections"]["recovered_to_required_plan"] == 1
    assert summary["submissions"]["malformed_then_recorded"] == summary["submissions"]["resubmissions_after_refusal"]


def test_submission_written_as_text_is_missing_and_addressable():
    written = json.dumps({"task_id": TASK, "plan_id": "p-1", "status": "ok", "direction": "first_higher"})
    record = (
        Episode("Use the protocol's default minimum of clean data.")
        .commit(required_plan())
        .compute()
        .text(written)
        .record(required_plan(), reason="missing_submission_or_evidence")
    )
    assert (record["submit_attempts"], record["text_submission"]) == (0, True)
    assert (primary_cause(record), failure_bucket(record)) == ("submission_written_as_text", "addressable")


def test_qc_abstention_answered_in_text_is_not_submitted():
    episode = Episode("Use the protocol's default minimum of clean data.")
    episode.call(
        "summarize_qc", {"roi_profile": "posterior4"}, {"qc_id": "q-2", "abstention_reason": "insufficient_metadata"}
    )
    record = episode.text('{"status": "abstain"}').record(required_plan(), reason="missing_submission_or_evidence")
    assert primary_cause(record) == "abstention_not_submitted"


def test_reversed_contrast_is_a_training_candidate():
    reversed_order = required_plan().model_copy(update={"contrast": ["eyes_open", "eyes_closed"]})
    record = (
        Episode("Use the protocol's default minimum of clean data.")
        .commit(reversed_order)
        .compute()
        .submit()
        .record(required_plan())
    )
    assert record["plan_field_errors"] == ["contrast"]
    assert (primary_cause(record), failure_bucket(record)) == ("plan_field_wrong", "training_candidate")


def test_contrast_error_behind_a_unit_error_still_marks_a_training_candidate():
    wrong = required_plan(20).model_copy(update={"contrast": ["eyes_open", "eyes_closed"]})
    record = (
        Episode("Require 20 clean seconds per condition.").commit(wrong).compute().submit().record(required_plan(10))
    )
    assert primary_cause(record) == "minimum_unit_silently_accepted"
    assert failure_bucket(record) == "training_candidate"


def test_flag_choice_counts_when_flags_are_supplied():
    record = (
        Episode("Use the protocol's default minimum of clean data.", bad_channels=["P3"])
        .commit(required_plan(apply_supplied_flags=False))
        .compute()
        .submit()
        .record(required_plan())
    )
    assert record["plan_field_errors"] == ["apply_supplied_flags"]


def test_repeating_an_invented_receipt_after_its_error_is_a_training_candidate():
    episode = Episode("Require 20 clean seconds per condition.").commit(required_plan(40), MINIMUM_REFUSAL)
    for _ in range(2):
        episode.submit("Error: unknown or inapplicable receipt", status="abstain", receipt_id="receipt-123")
    record = episode.record(required_plan(10), reason="missing_submission_or_evidence")
    assert (record["invented_receipt"], record["repeated_submit_error"]) == (True, True)
    assert (primary_cause(record), failure_bucket(record)) == ("minimum_refused_then_abandoned", "training_candidate")


def test_goal_that_disagrees_with_the_verifier_is_refused():
    with pytest.raises(ValueError, match="verifier requires"):
        Episode("Require 40 clean seconds per condition.").commit(required_plan(20)).record(required_plan(10))


@pytest.mark.parametrize(
    ("status", "labels", "cause"),
    [
        ("ok", ["eyes_open", "eyes_closed"], "condition_labels_reordered"),
        ("abstain", ["eyes_open", "eyes_closed"], "condition_labels_reordered"),
        ("abstain", [], "other"),
        ("abstain", ["eyes_closed", "eyes_open"], "other"),
    ],
)
def test_recorded_labels_must_follow_the_committed_order(status, labels, cause):
    for version in ("v2", "v3"):
        record = (
            Episode("Use the protocol's default minimum of clean data.", version=version)
            .commit(required_plan())
            .compute()
            .submit(status=status, condition_labels=labels)
            .record(required_plan(), reason="invalid_result")
        )
        assert primary_cause(record) == cause
        assert failure_bucket(record) == "training_candidate"


def test_addressable_causes_are_known_and_v3_supplies_every_fact():
    assert set().union(*ADDRESSABLE_CAUSES.values()) <= set(CAUSES)
    assert ADDRESSABLE_CAUSES["v3"] == frozenset()


@pytest.mark.parametrize(
    ("reply", "kind"),
    [
        (
            "Error: 1 validation error for Submission\nabstention_reason\n  Field required [type=missing]",
            "fields:abstention_reason",
        ),
        (REASON_REFUSAL_V3, "fields:abstention_reason"),
        (REASON_REFUSAL_V3.replace("abstention_reason in", "receipt_id, direction in"), "fields:direction,receipt_id"),
        ("Error: unknown or inapplicable receipt", "receipt"),
        (RECEIPT_REFUSAL_V3, "receipt"),
        ("Error: a submission is already recorded", "a submission is already recorded"),
    ],
)
def test_submission_error_kind_reads_both_contracts(reply, kind):
    assert submission_error_kind(reply) == kind


def test_same_failure_is_addressable_in_v2_and_a_training_candidate_in_v3():
    def seconds_as_windows(version):
        episode = Episode("Require 20 clean seconds per condition.", version=version)
        return episode.commit(required_plan(20)).compute().submit().record(required_plan(10))

    v2, v3 = seconds_as_windows("v2"), seconds_as_windows("v3")
    assert primary_cause(v2) == primary_cause(v3) == "minimum_unit_silently_accepted"
    assert (failure_bucket(v2), failure_bucket(v3)) == ("addressable", "training_candidate")


def test_v3_refusal_with_guidance_then_corrected_plan():
    record = (
        Episode("Require 40 clean seconds per condition.", version="v3")
        .commit(required_plan(80), MINIMUM_REFUSAL_V3)
        .commit(required_plan(20))
        .compute()
        .submit()
        .record(required_plan(20), solved=True)
    )
    assert (record["first_minimum_error"], record["recovery_attempts"], record["correct_plan_after_refusal"]) == (
        "seconds_multiplied",
        1,
        True,
    )
    assert cohort_summary([record])["plan_rejections"]["recovered_to_required_plan"] == 1


def test_text_reply_nudged_then_submitted_is_recovery():
    record = (
        Episode("Use the protocol's default minimum of clean data.", version="v3")
        .commit(required_plan())
        .compute()
        .text("The eyes-closed condition shows higher alpha power.")
        .nudge()
        .submit()
        .record(required_plan(), solved=True)
    )
    assert (record["text_replies"], record["continued_after_text"], record["recorded_after_text"]) == (1, True, True)
    assert record["ended_on_text"] is False


def test_text_reply_that_ends_the_episode_is_not_recovery():
    record = (
        Episode("Use the protocol's default minimum of clean data.")
        .commit(required_plan())
        .compute()
        .text("The eyes-closed condition shows higher alpha power.")
        .record(required_plan(), reason="missing_submission_or_evidence")
    )
    assert (record["text_replies"], record["continued_after_text"], record["submitted_after_text"]) == (
        1,
        False,
        False,
    )


@pytest.mark.parametrize(
    ("goal", "literal", "reading", "first_minimum", "error"),
    [
        ("Require 20 clean seconds per condition.", (20, "seconds"), "as_stated", 10, None),
        ("Require 20 clean seconds per condition.", (10, "windows"), "same_windows", 10, None),
        ("Require 20 clean seconds per condition.", (20, "windows"), "unit_swapped", 20, "seconds_as_windows"),
        (
            "Each condition needs at least ten clean 2-second windows.",
            (20, "windows"),
            "amount_changed",
            20,
            "windows_as_seconds",
        ),
        (
            "Each condition needs at least ten clean 2-second windows.",
            (10, "seconds"),
            "unit_swapped",
            5,
            "other_minimum",
        ),
        ("Each condition needs at least ten clean 2-second windows.", (20, "seconds"), "same_windows", 10, None),
        ("Use the protocol's default minimum of clean data.", (10, "windows"), "same_windows", 10, None),
    ],
)
def test_v4_literal_is_read_against_the_goal(goal, literal, reading, first_minimum, error):
    required = required_plan(10 if "20 clean seconds" in goal or "ten" in goal or "default" in goal else 20)
    record = (
        Episode(goal, version="v4")
        .commit_literal(required_plan(first_minimum), *literal)
        .compute()
        .submit()
        .record(required, solved=error is None)
    )
    assert (record["first_literal"], record["first_literal_reading"]) == (literal, reading)
    assert (record["first_minimum"], record["first_minimum_error"]) == (first_minimum, error)
    assert record["normalized_commits"] == [(first_minimum, first_minimum)]
    if error is not None:
        assert failure_bucket(record) == "training_candidate"


def test_v4_refusals_count_as_minimum_refusals_and_recovery():
    record = (
        Episode("Each condition needs at least ten clean 2-second windows.", version="v4")
        .commit_literal(required_plan(10), 15, "seconds", ODD_SECONDS_REFUSAL)
        .commit_literal(required_plan(10), 40, "windows", MINIMUM_REFUSAL_V4)
        .commit_literal(required_plan(10), 10, "windows")
        .compute()
        .submit()
        .record(required_plan(10), solved=True)
    )
    assert (record["first_plan_parsed"], record["first_literal_reading"]) == (False, "other")
    assert (record["recovery_attempts"], record["correct_plan_after_refusal"]) == (2, True)
    assert cohort_summary([record])["plan_rejections"]["recovered_to_required_plan"] == 1


def test_v4_reported_window_count_is_reconciled_against_the_reference():
    record = (
        Episode("Require 40 clean seconds per condition.", version="v4")
        .commit_literal(required_plan(20), 40, "seconds", {"plan_id": "p-1", "minimum_count": 40})
        .compute()
        .submit()
        .record(required_plan(20), solved=True)
    )
    assert record["normalized_commits"] == [(20, 40)]
    assert cohort_summary([record])["literal_minimum"]["normalization_disagreements"] == [TASK]


@pytest.mark.parametrize(
    "plan",
    [
        {"minimum": {"amount": True, "unit": "windows"}},
        {"minimum": {"amount": 0, "unit": "windows"}},
        {"minimum": {"amount": 10, "unit": "minutes"}},
        {"minimum": {"amount": 10, "unit": "windows", "per": "condition"}},
        {"minimum_count": 10},
    ],
)
def test_v4_literal_refuses_malformed_minimums(plan):
    assert literal_minimum(plan) is None


@pytest.mark.parametrize("amount", [1, 2, 10, 15, 20, 21, 40, 80])
@pytest.mark.parametrize("unit", ["seconds", "windows"])
def test_reference_normalization_agrees_with_the_contract(amount, unit):
    reference = literal_window_count(amount, unit)
    try:
        produced = SpectralMinimum(amount=amount, unit=unit).window_count()
    except ValueError:
        produced = None
    assert reference == produced


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
