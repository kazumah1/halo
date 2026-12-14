"""Check paired report grading with handwritten SQL and synthetic epochs only."""

import pytest

from projects.eeg.lab import epoch_tasks
from projects.eeg.lab.paired_grade import correct

_SPEC = {"metric": "erp", "summary": "mean", "first": "a", "second": "b", "channel": "Cz", "limit": 5, "minimum": 1}
_ROWS = [
    ("x", "a", "Cz", 1, 10, 12, 5),
    ("x", "a", "Cz", 2, 10, 16, 0),
    ("x", "b", "Cz", 1, 10, 10, 0),
    ("y", "a", "Cz", 1, 10, 10, 0),
    ("y", "b", "Cz", 1, 10, 12, 0),
    ("z", "a", "Cz", 1, 10, 10, 0),
    ("z", "b", "Cz", 1, 10, 10, 0),
    ("missing", "a", "Cz", 1, 10, 99, 0),
    ("missing", "b", "Cz", 1, 10, 10, 6),
]


def test_person_uses_all_people():
    spec = _SPEC | {"report": "person"}
    sql = epoch_tasks.gold(spec)
    assert correct(sql, spec, _ROWS)
    assert not correct(sql + " HAVING difference IS NOT NULL", spec, _ROWS)


@pytest.mark.parametrize(
    ("report", "fields", "wrong"),
    [
        ("variance", "28.0/3", "56.0/9"),
        ("se", "SQRT(28)/3", "SQRT(28.0/3)"),
        ("interval", "(2-1.96*SQRT(28))/3, (2+1.96*SQRT(28))/3", "4.12, -2.79"),
        ("positive", "SUM(difference > 0)*1.0/COUNT(difference)", "2.0/3"),
    ],
)
def test_equal_weight_for_contrasts_four_minus_two_and_zero(report, fields, wrong):
    spec = _SPEC | {"report": report}
    query = f"WITH paired AS ({epoch_tasks.gold(spec)}) SELECT COUNT(difference), AVG(difference), "
    assert correct(query + fields + " FROM paired", spec, _ROWS)
    assert not correct(query + wrong + " FROM paired", spec, _ROWS)


@pytest.mark.parametrize("report", ["variance", "se", "interval", "positive"])
def test_nulls_with_fewer_than_two_people(report):
    spec = _SPEC | {"report": report}
    nulls = "NULL, NULL" if report == "interval" else "NULL"
    for rows in ([], _ROWS[-2:]):
        assert correct(f"SELECT 0, NULL, {nulls}", spec, rows)
        assert not correct(f"SELECT 0, 0, {nulls}", spec, rows)
    field = "1" if report == "positive" else nulls
    assert correct(f"SELECT 1, 4, {field}", spec, _ROWS[:3])
    assert not correct("SELECT 1, 4, 0, 0" if report == "interval" else "SELECT 1, 4, 0", spec, _ROWS[:3])


def test_tolerance_and_zero_variance():
    spec = _SPEC | {"report": "interval"}
    rows = _ROWS[5:7] + [("w", *row[1:]) for row in _ROWS[5:7]]
    assert correct("SELECT 2, 0, -0.00001, 0.00001", spec, rows)
    assert not correct("SELECT 2, 0, 0, 0.000011", spec, rows)


@pytest.mark.parametrize(
    "sql",
    [
        None,
        "",
        "SELECT 1, 4",
        "SELECT 1, 4, 1, NULL",
        "SELECT 1, 4, 1 LIMIT 0",
        "SELECT 1, 4, 1 UNION ALL SELECT 1, 4, 1",
        "SELECT 1.0, 4, 1",
        "SELECT 1, '4', 1",
        "SELECT 1, 4, NULL",
        "SELECT 1, 4, 1e999",
        "SELECT 1, 4, 1; SELECT 1",
        "SELECT 1, 4, 1 FROM sqlite_schema LIMIT 1",
        "SELECT 1, 4, 1 WHERE RANDOM() IS NOT NULL",
        "SELECT 1, 4, 1" + " " * 8192,
    ],
)
def test_reject_bad_queries(sql):
    assert not correct(sql, _SPEC | {"report": "positive"}, _ROWS[:3])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
