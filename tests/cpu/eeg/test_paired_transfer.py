"""Check transfer design and contrast direction with synthetic data."""

import json
from collections import Counter

import pytest

from projects.eeg.lab import epoch_tasks, paired_tasks
from projects.eeg.lab import paired_transfer as study


def test_frozen_requests():
    assert study.freeze() == json.loads(study.LOCK.read_bytes())
    assert {k: len(v) for k, v in study.design().items()} == {
        "plain": 64,
        "ascending": 64,
        "descending": 64,
        "motor": 480,
        "general": 144,
    }
    coverage = Counter()
    for key, spec, text in study.imagery():
        index, report, direction, order = key.split("-")
        assert spec["first"] == ("left", "right")[int(direction)]
        assert text.endswith(('["left","right"]', '["right","left"]')[int(order)])
        coverage[index, report] += 1
    assert len(coverage) == 120 and set(coverage.values()) == {4}


def test_motor_direction():
    for _, spec, _ in list(study.imagery())[0:20:4]:
        rows = epoch_tasks.rows(spec, 123)
        for label, target in (("ok", spec), ("reverse", paired_tasks.opposite(spec))):
            row = {"text": paired_tasks.gold(target), "finish": "stop"}
            assert study._status(row, spec, [rows]) == label
            assert study._status(row | {"finish": "length"}, spec, [rows]) == "length"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
