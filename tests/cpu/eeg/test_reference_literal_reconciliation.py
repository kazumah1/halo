"""Production's v4 literal-minimum path agrees with the reference prediction and the audit on a real episode, and a
normalization that reads seconds as windows is caught."""

import json

import pytest

from projects.eeg.contracts.records import AnalysisPlan, SpectralMinimum, VerifierSpec
from projects.eeg.evaluation.analytic import build_alpha_recording
from projects.eeg.evaluation.cases import write_public_case
from projects.eeg.evaluation.literal_reconciliation import READINGS, reading_literal, reconcile

GOAL = "Compare alpha power, eyes closed versus eyes open. Require 20 clean seconds per condition."


@pytest.fixture
def cohort(tmp_path):
    root = tmp_path / "public"
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0}, channels=("O1", "O2", "P3", "P4"))
    case = write_public_case(root, "literal", rec, "alpha_compare", GOAL)
    plan = AnalysisPlan(
        protocol_id="alpha_welch_v0",
        roi_profile="posterior4",
        contrast=["eyes_closed", "eyes_open"],
        condition_map=rec.condition_map,
        minimum_count=10,
        apply_supplied_flags=True,
    )
    verifier = VerifierSpec(
        task_id=case.task_id,
        input_digest=case.input_digest,
        registry_version=case.registry_version,
        required_plan=plan,
    )
    dataset = tmp_path / "development.jsonl"
    dataset.write_text(json.dumps({"task_id": case.task_id, "verifier_spec": verifier.model_dump_json()}) + "\n")
    return root, dataset


@pytest.mark.parametrize(
    ("goal", "expected"),
    [
        (GOAL, [(20, "seconds"), (10, "windows"), (20, "windows"), (40, "seconds")]),
        (
            "Each condition needs at least ten clean 2-second windows.",
            [(10, "windows"), (20, "seconds"), (10, "seconds"), (20, "windows")],
        ),
        ("Use the protocol's default minimum of clean data.", [None, (10, "windows"), None, (20, "windows")]),
    ],
)
def test_readings_write_the_literal_they_name(goal, expected):
    assert [reading_literal(goal, reading) for reading in READINGS] == expected


def test_production_grade_matches_the_reference_for_every_reading(cohort):
    report = reconcile(*cohort)
    assert report["mismatches"] == []
    solved = {row["reading"]: row["solved"] for row in report["outcomes"]}
    assert solved == {"as_stated": True, "same_windows": True, "unit_swapped": False, "amount_changed": False}


def test_a_normalization_that_reads_seconds_as_windows_is_reported(cohort, monkeypatch):
    monkeypatch.setattr(SpectralMinimum, "window_count", lambda self: self.amount)
    report = reconcile(*cohort)
    flagged = {row["reading"]: row for row in report["mismatches"]}
    assert set(flagged) == {"as_stated"}  # 40 s read as 40 windows is refused, so no count is reported
    assert flagged["as_stated"]["grade_matches_reference"] is False
    assert flagged["as_stated"]["tool_count_matches_reference"] is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
