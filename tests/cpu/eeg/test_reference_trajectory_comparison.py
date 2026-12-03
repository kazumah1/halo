"""The v2-to-v3 comparison pairs episodes by task and counts each transition the contract change could cause."""

import gzip
import json

import pytest

from projects.eeg.evaluation.trajectory_audit import audit
from projects.eeg.evaluation.trajectory_comparison import compare

from ._trajectory_support import (
    MINIMUM_REFUSAL,
    MINIMUM_REFUSAL_V3,
    RECEIPT_REFUSAL_V3,
    Episode,
    required_plan,
    verifier,
)

SECONDS_20 = "Require 20 clean seconds per condition."
SECONDS_40 = "Require 40 clean seconds per condition."
DEFAULT = "Use the protocol's default minimum of clean data."
WINDOWS_10 = "Each condition needs at least ten clean 2-second windows."
TEXT_ANSWER = "The eyes-closed condition shows higher alpha power."
WRITTEN_SUBMISSION = json.dumps({"task_id": "text-recovered", "plan_id": "p-1", "status": "ok"})


def _cohort():
    """Five tasks, each with its v2 and v3 episode: (task_id, required plan, v2 row, v3 row)."""

    def episode(goal, version, task_id):
        return Episode(goal, version=version, task_id=task_id)

    unit_fixed = (
        "seconds-fixed",
        required_plan(10),
        episode(SECONDS_20, "v2", "seconds-fixed").commit(required_plan(20)).compute().submit().row(),
        episode(SECONDS_20, "v3", "seconds-fixed").commit(required_plan(10)).compute().submit().row(solved=True),
    )
    refusal_corrected = (
        "refusal-corrected",
        required_plan(20),
        episode(SECONDS_40, "v2", "refusal-corrected")
        .commit(required_plan(80), MINIMUM_REFUSAL)
        .text("Only 10 or 20 clean seconds are allowed.")
        .row(reason="missing_submission_or_evidence"),
        episode(SECONDS_40, "v3", "refusal-corrected")
        .commit(required_plan(80), MINIMUM_REFUSAL_V3)
        .commit(required_plan(20))
        .compute()
        .submit()
        .row(solved=True),
    )
    text_recovered = (
        "text-recovered",
        required_plan(),
        episode(DEFAULT, "v2", "text-recovered")
        .commit(required_plan())
        .compute()
        .text(WRITTEN_SUBMISSION)
        .row(reason="missing_submission_or_evidence"),
        episode(DEFAULT, "v3", "text-recovered")
        .commit(required_plan())
        .compute()
        .text(TEXT_ANSWER)
        .nudge()
        .submit()
        .row(solved=True),
    )
    unit_introduced = (
        "windows-introduced",
        required_plan(10),
        episode(WINDOWS_10, "v2", "windows-introduced").commit(required_plan(10)).compute().submit().row(solved=True),
        episode(WINDOWS_10, "v3", "windows-introduced").commit(required_plan(20)).compute().submit().row(),
    )
    receipt_recovered = (
        "receipt-recovered",
        required_plan(),
        episode(DEFAULT, "v2", "receipt-recovered").commit(required_plan()).compute().submit().row(solved=True),
        episode(DEFAULT, "v3", "receipt-recovered")
        .commit(required_plan())
        .compute()
        .submit(RECEIPT_REFUSAL_V3, receipt_id="receipt-123")
        .submit()
        .row(solved=True),
    )
    return [unit_fixed, refusal_corrected, text_recovered, unit_introduced, receipt_recovered]


def _write(tmp_path, cohort):
    dataset = tmp_path / "development.jsonl"
    dataset.write_text(
        "".join(
            json.dumps({"task_id": task_id, "verifier_spec": verifier(required, task_id).model_dump_json()}) + "\n"
            for task_id, required, _, _ in cohort
        )
    )
    paths = {}
    for index, version in enumerate(("v2", "v3"), start=2):
        rows = [{"type": "meta", "env_kwargs": {"contract_version": version}}]
        rows += [case[index] for case in cohort]
        text = "".join(json.dumps(row) + "\n" for row in rows)
        paths[version] = tmp_path / f"{version}.jsonl.gz"
        paths[version].write_bytes(gzip.compress(text.encode()))
    return dataset, paths


@pytest.fixture
def report(tmp_path):
    dataset, paths = _write(tmp_path, _cohort())
    return compare(audit(paths["v2"], dataset), audit(paths["v3"], dataset))


def test_runs_carry_their_contracts(report):
    assert (report["runs"]["before"]["contract_version"], report["runs"]["after"]["contract_version"]) == ("v2", "v3")
    assert report["cases"] == 5


def test_first_plan_unit_errors_pair_by_task(report):
    unit = report["first_plan_unit_errors"]
    assert unit["transitions"] == {"fixed": 1, "persisted": 1, "correct_in_both": 2, "introduced": 1}
    assert unit["examples"]["fixed"] == ["seconds-fixed"]
    assert unit["examples"]["persisted"] == ["refusal-corrected"]
    assert unit["examples"]["introduced"] == ["windows-introduced"]
    before, after = (
        report["runs"]["before"]["first_plan_unit_errors"],
        report["runs"]["after"]["first_plan_unit_errors"],
    )
    assert (before["seconds_as_windows"], before["seconds_multiplied"], before["windows_as_seconds"]) == (1, 1, 0)
    assert (after["seconds_as_windows"], after["seconds_multiplied"], after["windows_as_seconds"]) == (0, 1, 1)


def test_refused_plan_correction(report):
    assert report["runs"]["before"]["refused_plan_correction"] == {
        "episodes": 1,
        "recommitted": 0,
        "reached_required_plan": 0,
        "solved": 0,
    }
    assert report["runs"]["after"]["refused_plan_correction"] == {
        "episodes": 1,
        "recommitted": 1,
        "reached_required_plan": 1,
        "solved": 1,
    }


def test_text_reply_recovery(report):
    before, after = report["runs"]["before"]["text_reply_recovery"], report["runs"]["after"]["text_reply_recovery"]
    assert (before["episodes"], before["continued"], before["recorded_after"]) == (2, 0, 0)
    assert (
        after["episodes"],
        after["continued"],
        after["submitted_after"],
        after["recorded_after"],
        after["solved"],
    ) == (
        1,
        1,
        1,
        1,
        1,
    )


def test_bad_submission_recovery(report):
    assert report["runs"]["before"]["submission_error_recovery"]["episodes"] == 0
    assert report["runs"]["after"]["submission_error_recovery"] == {
        "episodes": 1,
        "kinds": {"receipt": 1},
        "recorded_after": 1,
        "solved": 1,
    }


def test_final_solves_and_the_v3_failure_split(report):
    assert report["solves"]["transitions"] == {"after_only": 3, "both": 1, "before_only": 1}
    assert report["solves"]["examples"]["before_only"] == ["windows-introduced"]
    assert (report["runs"]["before"]["solved"], report["runs"]["after"]["solved"]) == (2, 4)
    assert report["runs"]["before"]["split"] == {"addressable": 3}
    assert report["runs"]["after"]["split"] == {"training_candidate": 1}
    assert report["after_failures"] == {"minimum_unit_silently_accepted": ["windows-introduced"]}
    assert report["by_wording"]["seconds"] == {"cases": 2, "unit_errors": [2, 1], "solved": [0, 2]}


def test_runs_over_different_tasks_are_refused(tmp_path):
    cohort = _cohort()
    dataset, paths = _write(tmp_path, cohort)
    full = audit(paths["v2"], dataset)
    partial = {**full, "episodes": full["episodes"][:-1]}
    with pytest.raises(ValueError, match="different tasks"):
        compare(full, partial)


def test_runs_with_a_different_required_plan_are_refused(tmp_path):
    dataset, paths = _write(tmp_path, _cohort())
    before, after = audit(paths["v2"], dataset), audit(paths["v3"], dataset)
    changed = {**after["episodes"][0], "required_plan": {**after["episodes"][0]["required_plan"], "roi_profile": "x"}}
    with pytest.raises(ValueError, match="required plan differs"):
        compare(before, {**after, "episodes": [changed, *after["episodes"][1:]]})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
