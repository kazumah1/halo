"""Verify oddball conversion and scoring with synthetic signals and scripted SQL only."""

import json
from collections import Counter
from itertools import product

import numpy as np
import pytest

from projects.eeg.lab import paired_oddball as panel
from projects.eeg.lab import paired_tasks, task


@pytest.mark.parametrize("paradigm", ["visual", "auditory"])
def test_signed_windows_and_counts(paradigm):
    auditory = paradigm == "auditory"
    step = 300 if auditory else 500
    a, b = panel._NAMES[paradigm]
    channels = np.full((4, 5 * step), -10.0)
    events = [(step * i + 100, cue) for i, cue in enumerate((a, a, a, a, b))]
    for onset, _ in events:
        channels[:3, onset] += 15
        for start, end, shift in [(63, 113, 3), (125, 175, -5)] if auditory else [(50, 100, 3), (150, 300, -5)]:
            channels[:3, onset + start : onset + end] += shift
            channels[:3, onset + end] += 30
    channels[0, step + 100] += 101
    channels[-1, 2 * step] += 101
    channels[1, 3 * step : 4 * step] = 0
    channels[-1, 4 * step] += 100
    events.extend([(99, b), (events[-1][0] + 1, a)])
    tables = panel._extract("p", paradigm, channels, events)
    expected = panel.erp.measurements(channels, events, auditory)
    panel._check(tables, expected)
    for rows, voltage in zip(tables.values(), (-7, -15), strict=True):
        assert len(rows) == 14
        assert all(row[4:6] == (-10, voltage) for row in rows)
        assert sum(row[-1] > 100 for row in rows) == 4
        assert sum(row[-1] == 100 for row in rows) == 3
    expected[0]["n"] += 1
    with pytest.raises(ValueError, match="counts"):
        panel._check(tables, expected)


def test_prompt_only_grid_and_receipt(tmp_path, monkeypatch):
    grid = Counter()
    for key, (spec, text) in panel.design().items():
        paradigm, _, report, d, order = key.split("-")
        names = panel._NAMES[paradigm]
        assert spec["first"] == names[int(d)]
        assert f"subtract {spec['second']} from {spec['first']}" in text
        assert text.endswith(task.encode(names[::-1] if int(order) else names))
        assert "signed window means" in text and "positive." not in text and "Power means" not in text
        assert spec["metric"] == "erp" and spec["limit"] == 100
        grid[paradigm, spec["channel"], spec["summary"], spec["minimum"], report] += 1
    assert len(grid) == 120 and set(grid.values()) == {4}

    def mock(adapter, path, *, requests, retrained_sha256):
        assert adapter == tmp_path / "adapter" and retrained_sha256 == "receipt"
        assert Counter(key["arm"] for key, _ in requests) == {"base": 480, "varied": 480}
        assert all(body["seed"] == 1042 and key["repetition"] == 1 for key, body in requests)

    (tmp_path / "checkpoint.json").write_text(json.dumps({"adapter": {"adapter_model.safetensors": "receipt"}}))
    monkeypatch.setattr(panel.confirm, "generate", mock)
    panel.generate(tmp_path, tmp_path / "answers", base=True)


def test_two_windows_and_complete_blocks(tmp_path, monkeypatch):
    tables = {}
    for paradigm, windows in panel._WINDOWS.items():
        a, b = panel._NAMES[paradigm]
        site = panel._SITES[paradigm][0]
        tables[paradigm] = {
            name: [
                (f"test-{p}", cue, site, trial, -1, shift if cue == a else 0, 100)
                for p, cue, trial in product(range(24), (a, b), range(20))
            ]
            for (name, _, _), shift in zip(windows, (1, 2), strict=True)
        }
    epochs = tmp_path / "epochs.json"
    epochs.write_text(task.encode({"tables": tables, "sha256": task.fingerprint(tables)}))
    answers = tmp_path / "scripted.jsonl"
    jobs = panel.requests()[:4]
    monkeypatch.setattr(panel, "requests", lambda base: jobs)
    records = []
    for i, (key, _) in enumerate(jobs):
        spec = panel.design()[key["id"]][0]
        sql = paired_tasks.gold(paired_tasks.opposite(spec) if i == 1 else spec)
        if i == 2:
            sql = "SELECT person, -1 FROM epochs GROUP BY person"
        records.append(key | {"text": sql, "finish": "length" if i == 3 else "stop"})
    answers.write_text("\n".join(map(task.encode, records)))
    result = panel.score(answers, epochs)
    assert "test-" not in task.encode(result)
    assert result["arms"]["varied"]["all"] == {
        "requests": 4,
        "blocks": 1,
        "complete": 0,
        "ok": 1,
        "reverse": 1,
        "miss": 1,
        "length": 1,
    }
    tables["visual"].pop("100-200ms")
    epochs.write_text(task.encode({"tables": tables, "sha256": task.fingerprint(tables)}))
    with pytest.raises(ValueError, match="Both windows"):
        panel.score(answers, epochs)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
