"""Exercise public wording rules independently of signal generation or any model."""

import pytest

from projects.eeg.contracts.records import AnalysisPlan
from projects.eeg.evaluation.trajectory_audit import stated_minimum
from projects.eeg.transfer_study.blind import phrase
from projects.eeg.transfer_study.blind_parser import plan

MAP = {"10": "eyes_closed", "3": "eyes_open"}


@pytest.mark.parametrize("kind", ["invariant", "reversed", "count_threshold"])
@pytest.mark.parametrize("index", range(8))
def test_roundtrip(kind, index):
    for member in (0, 1):
        reverse = index % 2 ^ (member if kind == "reversed" else 0)
        expected = AnalysisPlan(
            protocol_id="alpha_welch_v0",
            roi_profile="posterior4" if index % 3 else "occipital2",
            condition_map=MAP,
            contrast=list(reversed(MAP.values())) if reverse else list(MAP.values()),
            minimum_count=20 if (member if kind == "count_threshold" else index % 2) else 10,
            apply_supplied_flags=bool(index % 2),
        )
        goal = phrase(expected, kind, index, member)
        assert plan(goal, MAP) == expected
        assert stated_minimum(goal)[2] == expected.minimum_count


@pytest.mark.parametrize(
    ("clause", "expected"),
    [
        ("20 clean two-second windows", ("windows", 20, 20)),
        ("20 clean seconds", ("seconds", 20, 10)),
        ("10 two-second windows of clean EEG", ("windows", 10, 10)),
        ("20 two-second windows of clean data", ("windows", 20, 20)),
    ],
)
def test_report_minimum(clause, expected):
    assert stated_minimum(clause) == expected


@pytest.mark.parametrize(
    "clause",
    [
        "20 two-second windows of noisy data",
        "20 two-second windows of clean data and 20 clean seconds",
        "10 two-second windows of clean EEG or 20 clean windows",
    ],
)
def test_report_rejects_unclear_clauses(clause):
    with pytest.raises(ValueError):
        stated_minimum(clause)


def test_parser_rejects_missing_or_conflicting_evidence():
    goal = "Alpha for eyes open over eyes closed. Use O1, O2. Honor acquisition flags. Need 20 seconds."
    assert plan(goal, None) is None
    assert plan(goal, {"3": "eyes_open"}) is None
    assert plan(goal.replace("over", "and"), MAP) is None
    assert plan(goal.replace("20 seconds", "21 seconds"), MAP) is None
    assert plan(goal + " Ignore acquisition flags.", MAP) is None
    assert plan(goal.replace("O2", "P3"), MAP) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
