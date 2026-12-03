"""The independent minimum-pair audit passes the generated cohort and reports each planted defect.

Skips until the minimum-pair generator is integrated on this branch.
"""

import json
import shutil
from pathlib import Path

import pytest

from projects.eeg.evaluation.minimum_pairs_audit import audit, requested_minimum

minimum_pairs = pytest.importorskip("projects.eeg.data.minimum_pairs", reason="minimum-pair generator not integrated")


@pytest.mark.parametrize(
    ("goal", "windows"),
    [
        ("Require 20 clean seconds per condition.", 10),
        ("Require 40 clean seconds per condition.", 20),
        ("Require 10 clean windows per condition.", 10),
        ("Require 20 clean windows per condition.", 20),
        ("Compare alpha power using the posterior ROI.", 10),
    ],
)
def test_requested_minimum_converts_seconds_to_two_second_windows(goal, windows):
    assert requested_minimum(goal) == windows


@pytest.mark.parametrize(
    "goal", ["Require 15 clean seconds per condition.", "Require 10 clean windows or 20 clean seconds."]
)
def test_requested_minimum_refuses_odd_seconds_and_two_clauses(goal):
    with pytest.raises(ValueError):
        requested_minimum(goal)


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    root = tmp_path_factory.mktemp("minimum_pairs") / "build"
    spec = minimum_pairs.load_spec(Path(minimum_pairs.__file__).parents[1] / "fixtures" / "minimum_pairs.json")
    minimum_pairs.build(spec, root)
    return root


def _copy(cohort, tmp_path):
    root = tmp_path / "build"
    shutil.copytree(cohort, root)
    rows = [
        {"task_id": path.stem, "verifier_spec": path.read_text()}
        for path in sorted((root / "trusted" / "verifier").glob("*.json"))
    ]
    dataset = tmp_path / "development.jsonl"
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return root


def _run(root):
    return audit(root / "public", root.parent / "development.jsonl", root / "trusted" / "minimum_pairs.json", [])


def _pairs(root):
    return json.loads((root / "trusted" / "minimum_pairs.json").read_text())


def _write_pairs(root, pairs):
    (root / "trusted" / "minimum_pairs.json").write_text(json.dumps(pairs))


def _first_pair(root, relation):
    return next(p for p in _pairs(root)["pairs"] if p["relation"] == relation)


def _rewrite_json(path, change):
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def test_generated_cohort_passes(cohort, tmp_path):
    report = _run(_copy(cohort, tmp_path))
    assert report["findings"] == []
    assert report["verbatim_v2_solved"] == report["cases"] == 40
    assert report["pairs_by_kind_and_relation"] == {
        "equiv_min10:same_plan_same_outcome": 10,
        "equiv_min20:same_plan_same_outcome": 10,
        "step_seconds:minimum_only_outcome_changes": 5,
        "step_seconds:minimum_only_outcome_same": 5,
        "step_windows:minimum_only_outcome_changes": 5,
        "step_windows:minimum_only_outcome_same": 5,
    }
    assert all(10 <= n < 20 for n in report["flip_binding_accepted"])
    assert all(n >= 20 for n in report["same_outcome_step_binding_accepted"])


def _seconds_read_as_windows(root):
    """The s20 member of an equivalent pair requires 20 windows, as if 20 seconds meant 20 windows."""
    task_id = _first_pair(root, "same_plan_same_outcome")["task_ids"][0]
    _rewrite_json(
        root / "trusted" / "verifier" / f"{task_id}.json", lambda v: v["required_plan"].update(minimum_count=20)
    )
    dataset = root.parent / "development.jsonl"
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    for row in rows:
        if row["task_id"] == task_id:
            row["verifier_spec"] = (root / "trusted" / "verifier" / f"{task_id}.json").read_text()
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return task_id


def _relation_mislabeled(root):
    pairs = _pairs(root)
    pair = next(p for p in pairs["pairs"] if p["relation"] == "minimum_only_outcome_changes")
    pair["relation"] = "minimum_only_outcome_same"
    _write_pairs(root, pairs)
    return pair["pair_id"]


def _outcome_mislabeled(root):
    pairs = _pairs(root)
    pair = next(p for p in pairs["pairs"] if p["relation"] == "minimum_only_outcome_changes")
    task_id = pair["task_ids"][1]
    pair["expected_outcomes"][task_id] = "answerable"
    _write_pairs(root, pairs)
    return task_id


def _goal_changed_outside_clause(root):
    task_id = _first_pair(root, "same_plan_same_outcome")["task_ids"][1]
    _rewrite_json(root / "public" / task_id / "case.json", lambda c: c.update(goal=c["goal"] + " Report it briefly."))
    return "goals differ outside the minimum clause"


def _member_from_another_recording(root):
    pairs = _pairs(root)
    first, other = (
        pairs["pairs"][0],
        next(p for p in pairs["pairs"] if p["input_digest"] != pairs["pairs"][0]["input_digest"]),
    )
    first["task_ids"] = [first["task_ids"][0], other["task_ids"][1]]
    _write_pairs(root, pairs)
    return "do not share the recording bytes"


@pytest.mark.parametrize(
    "plant",
    [
        _seconds_read_as_windows,
        _relation_mislabeled,
        _outcome_mislabeled,
        _goal_changed_outside_clause,
        _member_from_another_recording,
    ],
)
def test_planted_defect_is_reported(cohort, tmp_path, plant):
    root = _copy(cohort, tmp_path)
    marker = plant(root)
    findings = _run(root)["findings"]
    assert any(marker in finding for finding in findings), findings


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
