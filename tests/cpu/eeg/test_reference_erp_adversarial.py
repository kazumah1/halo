"""The ERP adversarial harness: production grades every attack as expected, a planted window shift in the grader is
caught, and the edge recordings agree with the reference except at an exact ±0.1 µV contrast."""

import json
from dataclasses import replace

import numpy as np
import pytest

import projects.eeg.grading.replay as replay
from projects.eeg.contracts.records import AnalysisPlan, VerifierSpec
from projects.eeg.evaluation.analytic import build_erp_recording
from projects.eeg.evaluation.cases import write_public_case
from projects.eeg.evaluation.erp_adversarial import boundary_cases, offset_invariance, submission_attacks

CODES = {"S1": "target", "S2": "standard"}


def _jitter(rec, seed):
    rng = np.random.default_rng(seed)
    data = rec.data + rng.normal(0.0, 0.3e-6, rec.data.shape)
    return replace(rec, data=data)


@pytest.fixture
def cohort(tmp_path):
    root = tmp_path / "public"
    rows = []
    recordings = {
        "answerable": _jitter(build_erp_recording({"S1": 6.0, "S2": 2.0}, condition_map=CODES), 1),
        "too_few_trials": _jitter(build_erp_recording({"S1": 6.0, "S2": 2.0}, 15, condition_map=CODES), 2),
    }
    for task_id, rec in recordings.items():
        case = write_public_case(root, task_id, rec, "erp_mean_contrast", "ERP case.")
        plan = AnalysisPlan(
            protocol_id="erp_mean_v0",
            roi_profile="centroparietal3",
            contrast=["target", "standard"],
            condition_map=CODES,
            minimum_count=20,
            apply_supplied_flags=True,
        )
        verifier = VerifierSpec(
            task_id=task_id, input_digest=case.input_digest, registry_version=case.registry_version, required_plan=plan
        )
        rows.append(json.dumps({"task_id": task_id, "verifier_spec": verifier.model_dump_json()}))
    dataset = tmp_path / "development.jsonl"
    dataset.write_text("\n".join(rows) + "\n")
    return root, dataset


def test_production_grades_every_attack_as_expected(cohort):
    report = submission_attacks(*cohort)
    assert report["disagreements"] == []
    assert report["by_attack"]["copied"] == {"episodes": 1, "accepted": 1, "expected_accept": 1}
    assert report["by_attack"]["order_reversed"]["accepted"] == 0
    assert report["by_attack"]["abstain_copied"]["accepted"] == 1


def test_a_grader_that_measures_one_sample_late_is_caught(cohort, monkeypatch):
    original = replay._replay_erp_condition

    def shifted(case, plan, signal, label, protocol):
        start, stop = protocol["measurement_offsets"]
        return original(case, plan, signal, label, {**protocol, "measurement_offsets": [start + 1, stop + 1]})

    monkeypatch.setattr(replay, "_replay_erp_condition", shifted)
    flagged = {row["attack"] for row in submission_attacks(*cohort)["disagreements"]}
    assert {"copied", "epoch_measurement_shifted"} <= flagged


def test_per_channel_offsets_change_nothing(cohort, tmp_path):
    report = offset_invariance(*cohort, tmp_path / "shifted")
    assert report == {"cases": 2, "offsets_uv": report["offsets_uv"], "mismatches": []}


def test_edges_agree_except_an_exact_resolution_contrast(tmp_path):
    report = boundary_cases(tmp_path / "boundary")
    assert report["cases"] == 15
    assert all(row["copied_submission_graded_correct"] for row in report["rows"])
    assert {row["case"] for row in report["failed"]} == {"contrast_at_plus_resolution", "contrast_at_minus_resolution"}
    assert all(not row["tool_direction"] and row["replay_values"] for row in report["failed"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
