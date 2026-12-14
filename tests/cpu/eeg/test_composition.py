"""Verify the full compositional development panel and its separate scoring key."""

import json
from collections import Counter
from hashlib import sha256
from itertools import product

import pytest

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.evaluation.pair_transfer import REVERSAL_MARGIN_DB
from projects.eeg.evaluation.trajectory_audit import stated_minimum
from projects.eeg.transfer_study import composition


def test_frozen_design(tmp_path, monkeypatch):
    monkeypatch.setattr(composition, "_git_head", lambda: "a" * 40)
    root = tmp_path / "qpanel"
    lock = composition.build(root)
    public, identity, freeze, _, items, tasks, pairs = composition.prepare(root)
    assert identity == lock["identity"]
    assert freeze["split"] == "development"
    assert len(tasks) == 32 and len(pairs) == 16
    assert len({t["recording"] for t in tasks.values()}) == 16
    key = (root / "parity.json").read_bytes()
    assert lock["parity_sha256"] == sha256(key).hexdigest()
    parity = json.loads(key)
    assert parity.keys() == tasks.keys()
    assert not list((root / "pilot").rglob("parity.json"))
    assert Counter(parity.values()) == {0: 16, 1: 16}

    units, references = Counter(), Counter()
    for tid, task in tasks.items():
        case = load_public_case(public, tid)
        assert case.bad_spans and case.bad_channels
        assert task["expected"] is None and abs(task["contrast"]) >= REVERSAL_MARGIN_DB
        plan = task["plan"]
        assert parity[tid] == int(
            (plan.roi_profile == "occipital2")
            ^ (plan.contrast[0] == "eyes_open")
            ^ plan.apply_supplied_flags
            ^ (plan.minimum_count == 20)
        )
        assert case.goal == items[tid]["prompt"]
        unit, _, windows = stated_minimum(case.goal)
        assert windows == plan.minimum_count
        assert ("P3 and P4" in case.goal) == (plan.roi_profile == "posterior4")
        assert ("Apply the supplied" in case.goal) == plan.apply_supplied_flags
        ref_first = case.goal.startswith("Taking")
        order = [name.replace("_", " ") for name in plan.contrast]
        assert (case.goal.index(order[1]) < case.goal.index(order[0])) == ref_first
        setting = composition.bits(plan)
        units[setting, unit] += 1
        references[setting, ref_first] += 1

    for setting in product((False, True), repeat=4):
        assert units[setting, "windows"] == units[setting, "seconds"] == 1
        assert references[setting, False] == references[setting, True] == 1
    for pair in pairs:
        a, b = pair["tasks"]
        assert parity[a] != parity[b]
        assert tasks[a]["recording"] == tasks[b]["recording"]
        assert tasks[a]["contrast"] == pytest.approx(-tasks[b]["contrast"])
        assert (
            items[a]["prompt"]
            .replace("eyes open", "X")
            .replace("eyes closed", "eyes open")
            .replace("X", "eyes closed")
            == items[b]["prompt"]
        )

    with pytest.raises(FileExistsError):
        composition.build(root, seed=43)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
