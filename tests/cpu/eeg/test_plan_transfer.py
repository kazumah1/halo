"""Numerical, pairing and leakage checks for the development-only extension."""

import json
from pathlib import Path

import numpy as np
import pytest

from projects.eeg.transfer_study import report
from projects.eeg.transfer_study.replay import verify_panel


def _tone():
    t = np.arange(160 * 60) / 160
    x = np.tile(np.sin(2 * np.pi * 10 * t) * 1e-5, (4, 1))
    return np.stack([x, 2 * x])


def test_eyes_closed_is_numerator():
    pytest.importorskip("mne")
    welch_check = pytest.importorskip("projects.eeg.transfer_study.real").welch_check

    data = _tone()
    for order, sign in ((data, 1), (data[::-1], -1)):
        check = welch_check(order, 160, 20)
        assert check["db"] == pytest.approx(sign * 10 * np.log10(4))
        assert check["clean_windows"] == [30, 30]


def test_retention_and_minimum_are_separate():
    pytest.importorskip("mne")
    welch_check = pytest.importorskip("projects.eeg.transfer_study.real").welch_check

    data = _tone()
    data[1, 0, : 15 * 320] = 0
    assert welch_check(data, 160, 10)["db"] is not None
    assert welch_check(data, 160, 20)["db"] is None
    data[1, 0, : 16 * 320] = 0
    assert welch_check(data, 160, 10)["db"] is None


def test_fixed_participant_set():
    root = Path(__file__).resolve().parents[3] / "agent-docs/eeg/transfer-study"
    unfiltered, filtered = [json.loads((root / f"{name}.json").read_text()) for name in ("unfiltered", "filtered")]
    assert [r["subject"] for r in unfiltered] == list(range(1, 25))
    for a, b in zip(unfiltered, filtered, strict=True):
        for key in ("subject", "roi", "minimum"):
            assert a[key] == b[key]
        for row in [a, b]:
            for version in ["native", "converted"]:
                counts = row[version]["clean_windows"]
                assert len(counts) == 2
                assert (min(counts) >= max(row["minimum"], 15)) == (row[version]["db"] is not None)


def test_no_duplicate_seed_or_subject_counting():
    assert report.SEEDS == (1042, 1043, 1044)
    gains = report.lineage_difference({"a": 1 / 3, "b": -1 / 3}, {"a": "real", "b": "real"})
    assert gains["lineages"] == 2
    assert gains["mean_difference"] == 0
    assert gains["lineage_bootstrap_interval"] == pytest.approx([-1 / 3, 1 / 3])


@pytest.mark.parametrize(
    "filename", ["frozen/freeze.json", "data/trusted/pairs.json", "pilot/trusted/development.jsonl"]
)
def test_panel_binds_tasks_pairs_and_freeze(tmp_path, filename):
    files = ["frozen/freeze.json", "data/trusted/pairs.json", "pilot/trusted/development.jsonl"]
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.write_text(name)
    freeze, pairs, dataset = [report.digest(name.encode()) for name in files]
    spec = {"identity": {"freeze_sha256": freeze, "dataset_sha256": dataset}, "pairs_sha256": pairs}
    verify_panel(tmp_path, spec)
    (tmp_path / filename).write_text("changed")
    with pytest.raises(ValueError, match="do not match"):
        verify_panel(tmp_path, spec)


def test_study_models_are_distinct():
    root = Path(__file__).resolve().parents[3] / "agent-docs/eeg/transfer-study"
    receipt = (root / "checkpoint.json").read_bytes()
    assert report.digest(receipt) == report.CANDIDATE != report.ORIGINAL
    assert json.loads(receipt)["training_inputs_sha256"] == report.digest((root / "inputs.json").read_bytes())
    assert json.loads((root / "inputs.json").read_text())["preflight_sha256"] == report.digest(
        (root / "eeg-preflight.json").read_bytes()
    )
    assert json.loads((root / "forced-choice.json").read_text())["receipt_sha256"] == report.CANDIDATE


def test_coverage_and_balanced_selection():
    pytest.importorskip("mne")
    select = pytest.importorskip("projects.eeg.transfer_study.balanced").select
    root = Path(__file__).resolve().parents[3] / "agent-docs/eeg/transfer-study"
    survey = json.loads((root / "coverage.json").read_bytes())
    assert not survey["excluded"]
    index = {(r["subject"], r["panel"], r["roi"], r["minimum"]): r for r in survey["conditions"]}
    assert len(index) == len(survey["conditions"]) == 109 * 8
    selection = select(survey)
    rows = json.loads((root / "balanced.json").read_bytes())
    assert len(rows) == len(selection) == 40
    assert min(selection) > 24
    assert sorted(selection) == [r["subject"] for r in rows]
    for row in rows:
        k, n, _, valid = selection[row["subject"]]
        assert k == {"occipital2": 2, "posterior4": 4}[row["roi"]]
        assert n == row["minimum"] == 10
        assert {"panel": "filtered", **row} == index[row["subject"], "filtered", row["roi"], 10]
        assert all((row[rate]["db"] is not None) == valid for rate in ("native", "converted"))
    for valid in (True, False):
        assert sum(value[-1] == valid for value in selection.values()) == 20
        for k in (2, 4):
            assert sum(v[0] == k and v[-1] == valid for v in selection.values()) == 10


def test_arithmetic_followup_preserves_strict_scoring():
    interpret = pytest.importorskip("projects.eeg.transfer_study.arithmetic").interpret
    grade = pytest.importorskip("projects.eeg.transfer_study.general").grade
    choice = {"message": {"content": "Final answer: 139"}, "finish_reason": "stop"}
    assert not grade("arithmetic", "139", choice)
    assert interpret(choice["message"]["content"]) == "139"
    assert interpret("139 or 138") is None
    assert interpret("= 139") is None
    assert interpret("The answer was 139 or 137") is None


def test_tool_screen_rejects_incorrect_arguments_and_duplicate_actions():
    grade = pytest.importorskip("projects.eeg.transfer_study.general").grade
    action = {"function": {"name": "room_calendar", "arguments": '{"room":"A1"}'}}
    choice = {"message": {"tool_calls": [action]}, "finish_reason": "tool_calls"}
    assert grade("tools", ("room_calendar", {"room": "A1"}), choice)
    assert not grade("tools", ("room_calendar", {"room": "A2"}), choice)
    choice["message"]["tool_calls"].append(action)
    assert not grade("tools", ("room_calendar", {"room": "A1"}), choice)


@pytest.mark.parametrize(
    ("panel", "people", "arms"), [("synthetic", 24, 6), ("real", 24, 6), ("filtered", 24, 3), ("balanced", 40, 3)]
)
def test_participant_level_reports(panel, people, arms):
    root = Path(__file__).resolve().parents[3] / "agent-docs/eeg/transfer-study"
    data = json.loads((root / f"results/{panel}.json").read_text())
    assert data["identity"] == json.loads((root / "isolation.json").read_text())[panel]["identity"]
    results = data["results"]
    assert len(results) == arms
    for arm in results.values():
        t = arm["trials"]
        assert len(t) == len({(x["recording"], x["seed"]) for x in t}) == 3 * people
        assert len({x["recording"] for x in t}) == people
        assert {x["seed"] for x in t} == set(report.SEEDS)
        assert arm["pairs"] == {k: sum(row[k] for row in t) for k in report.METRICS}
        assert len(arm["archives"]) == 3
        e = arm["episodes"]
        assert e["answer_cases"] + e["abstain_cases"] == 6 * people
        assert e["answer_success"] + e["abstain_success"] == e["native"]
        assert e["no_accepted_plan"] + e["incorrect_plan"] + e["correct_plan_committed"] == 6 * people
    a = results["candidate_checklist"]["pairs"]["native"]
    for key, b in [
        ("checklist_native", results["original_checklist"]["pairs"]["native"]),
        ("checklist_vs_base_client", results["base_checklist"]["pairs"]["verbatim_direct"]),
    ]:
        assert data["contrasts"][key]["lineages"] == people
        assert data["contrasts"][key]["mean_difference"] == pytest.approx((a - b) / (people * 3))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
