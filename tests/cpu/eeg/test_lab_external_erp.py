"""Protect the ds006018 event, timing and quality contract without downloading human recordings."""

from itertools import product

import numpy as np
import pytest

from projects.eeg.lab.external_erp import (
    SUFFIXES,
    measurements,
    requests,
    reversals,
    source,
    tones,
    trials,
    verify_sources,
)


def test_source_digest_refuses_replacements(tmp_path):
    for slot, suffix in product(range(24), SUFFIXES):
        path = source(tmp_path, slot, suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="checksum"):
        verify_sources(tmp_path)


def test_display_correction_accuracy_and_response_bounds():
    events = [{"value": "S 11", "sample": i} for i in range(10)]
    for i, (a, b) in enumerate(list(product(range(1, 6), repeat=2)) * 8):
        events.append({"value": f"S {a}{b}", "sample": (i + 1) * 1000})
        if i < 5:
            latency = [110, 510, 109, 511, 300][i]
            events.append({"value": "S202" if i == 4 else "S201", "sample": (i + 1) * 1000 + latency})
    assert list(trials(events)) == [(1010, "target"), (2010, "standard")]
    with pytest.raises(ValueError, match="balanced"):
        list(trials(events[:-1]))


def test_erp_reference_windows_and_artifacts():
    traces = np.full((4, 2000), 25.0)
    responses = [(100, "target"), (600, "target"), (1100, "target"), (1600, "standard")]
    for t, _ in responses:
        traces[:3, t] += 30  # stimulus sample must stay out of the baseline
        traces[:3, t + 50 : t + 100] += 3
        traces[:3, t + 150 : t + 300] += 8
        traces[:3, t + 300] += 80  # exclusive upper bound
    traces[0, 999] += 101  # reject the second target only for Cz
    traces[3, 1499] += 101  # reject the third target globally
    traces[3, 1999] += 100  # equality is admissible
    rows = measurements(traces, responses + [(1601, "standard")])
    assert len(rows) == 12
    for row in rows:
        assert row["n"] == (2 if row["condition"] == "target" and row["site"] != "Cz" else 1)
        assert row["value"] == {"100-200ms": 3, "300-600ms": 8}[row["feature"]]
    traces[0, :] = 0
    with pytest.raises(ValueError, match="No accepted epochs"):
        measurements(traces, responses)


def test_identical_table_with_one_plan_change():
    combinations = set()
    for slot in range(24):
        single, pooled = requests(slot, range(12))
        assert single["sites"] == ["Pz"] and pooled["sites"] == ["Cz", "Pz"]
        assert {key for key in single if single[key] != pooled[key]} == {"sites", "question", "id"}
        assert sorted(single["rows"]) == list(range(12))
        combinations.add((single["first"], single["minimum"], single["margin"]))
    assert combinations == set(product(("target", "standard"), (20, 30, 34), (0.5, 2, 4, 6)))


def test_tones_exclude_pre_standards_and_retain_all_recorded_test_tones():
    events = [
        {"sample": i * 300, "value": value}
        for i, value in enumerate(["S180"] * 15 + ["S 70", "S 80"] * 70 + ["S 80"] * 193)
    ]
    responses = list(tones(events))
    assert responses[:2] == [(4510, "rare"), (4810, "frequent")]
    assert len(responses) == 333
    with pytest.raises(ValueError, match="70 deviants"):
        list(tones(events[1:]))


def test_auditory_window_ceilings_and_contrast_reversal():
    traces = np.zeros((4, 600))
    for t in (100, 400):
        traces[:3, t + 62] = 50
        traces[:3, t + 63 : t + 113] = 3
        traces[:3, t + 113] = 50
        traces[:3, t + 125 : t + 175] = 5
    rows = measurements(traces, [(100, "rare"), (400, "frequent")], auditory=True)
    assert len(rows) == 12
    for row in rows:
        assert row["value"] == {"125-225ms": 3, "250-350ms": 5}[row["feature"]]
    settings = set()
    for slot in range(24):
        a, b = reversals(slot, rows)
        assert {key for key in a if a[key] != b[key]} == {"id", "question", "first", "second"}
        assert a["first"] == b["second"] == "rare"
        assert a["second"] == b["first"] == "frequent"
        settings.add((tuple(a["sites"]), a["minimum"], a["margin"]))
    assert settings == set(product((("Fz",), ("FC1", "FC2")), (20, 35, 50), (0.25, 0.5, 1, 2)))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
