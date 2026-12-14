"""Quality boundaries and held-out combinations for tabulated EEG analysis."""

import pytest

from projects.eeg.lab.synthesis import examples
from projects.eeg.lab.task import encode, grade, messages, solve


def test_export_excludes_eval_settings():
    seen = set()
    for _, case, chat in examples():
        assert grade(case, chat[-1]["content"])["solve"]
        sites = set(case["sites"])
        if case["family"] == "erp" and case["feature"] == "300-600ms":
            assert sites != {"Pz", "Cz"}
        if case["family"] == "alpha" and case["first"] == "open":
            assert sites != {"O1", "O2"}
        if case["family"] == "mu":
            assert len(sites) == 1
        table = encode(case["rows"])
        assert table not in seen
        seen.add(table)
    assert len(seen) == 1088


def test_failed_includes_only_required_rows_and_no_answer_leak():
    _, case, _ = next(examples())
    for row in case["rows"]:
        row["n"] = case["minimum"]
    target = solve(case["rows"], case)
    assert not target["failed"]
    for row in case["rows"]:
        row["n"] -= 1
    target = solve(case["rows"], case)
    assert len(target["failed"]) == 2 * len(case["sites"])
    assert target["difference"] is None
    assert target["decision"] == "insufficient"
    for layout in ("json", "table"):
        assert messages(case, layout) == messages({"rows": case["rows"], "question": case["question"]}, layout)
    for text in [
        "{}",
        "null",
        '{"minimum":1,"minimum":2}',
        encode(target | {"failed": []}),
        encode(target | {"difference": False}),
    ]:
        assert not grade(case, text)["solve"]
    with pytest.raises(ValueError, match="unique"):
        solve(case["rows"] * 2, case)


def test_exact_boundary():
    _, case, _ = next(examples())
    for row in case["rows"]:
        row["n"] = case["minimum"]
        row["value"] = 0.3 if row["condition"] == case["first"] else 0.1
    result = solve(case["rows"], case | {"margin": 0.2})
    assert result["decision"] == "within" and result["difference"] == 0.2


def test_no_surviving_windows():
    _, case, _ = next(examples())
    for row in case["rows"]:
        row.update(n=0, value=None)
    assert solve(case["rows"], case)["decision"] == "insufficient"
    for row in case["rows"]:
        row["n"] = case["minimum"]
    with pytest.raises(ValueError, match="finite"):
        solve(case["rows"], case)


def test_numeric_precision_and_schema():
    _, case, _ = next(examples())
    case["margin"] = 0.1
    text = encode(solve(case["rows"], case))
    assert grade(case, text)["solve"]
    assert not grade(case, text.replace('"margin":0.1', '"margin":0.100000000000000001'))["solve"]
    assert not grade(case, text.replace('"margin":0.1', '"margin":-1'))["schema"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
