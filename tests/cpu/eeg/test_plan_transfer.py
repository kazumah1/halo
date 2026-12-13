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
