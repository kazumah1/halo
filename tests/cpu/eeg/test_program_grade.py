"""Exercise the hidden cohorts, decimal oracle and guarded query runner with handwritten SQL only."""

from decimal import Decimal
from itertools import batched, product

import pytest

from projects.eeg.lab.program_grade import _reference, cohorts, grade, grade_rows
from projects.eeg.lab.program_holdout import cases


def _gold(case):
    sites = ", ".join("'" + site + "'" for site in case["selected"])
    return f"""WITH scores AS (
    SELECT subject, MIN(n) AS kept,
           ROUND(AVG(CASE WHEN condition='{case["first"]}' THEN value END)
               - AVG(CASE WHEN condition='{case["second"]}' THEN value END), 4) AS d
    FROM eeg WHERE feature='{case["feature"]}' AND site IN ({sites}) GROUP BY subject
    )
    SELECT subject, CASE WHEN kept >= {case["minimum"]} THEN d END,
           CASE WHEN kept < {case["minimum"]} THEN 'insufficient'
                WHEN d > {case["margin"]} THEN 'higher'
                WHEN d < -{case["margin"]} THEN 'lower' ELSE 'within' END
    FROM scores ORDER BY subject DESC;"""


def test_every_edit_changes_the_required_query_on_the_same_two_cohorts():
    for a, b in batched(cases(), 2):
        assert list(cohorts(a)) == list(cohorts(b))
        assert all(grade(a, _gold(a)).values())
        assert all(grade(b, _gold(b)).values())
        assert not grade(b, _gold(a))["solve"]


def test_counterfactual_products_cover_exact_boundaries_missing_data_and_distractors():
    case = next(cases(175))
    margin = Decimal(case["margin"])
    left, right = cohorts(case)
    assert left != right
    for rows in (left, right):
        target = _reference(case, rows)
        assert len(target) == 24
        assert (None, "insufficient") in target.values()
        for value in (0, margin, -margin):
            assert (value, "within") in target.values()
        assert (margin + Decimal(".01"), "higher") in target.values()
        assert (-margin - Decimal(".01"), "lower") in target.values()
        expected = set(product(target, case["conditions"], case["sites"], case["features"]))
        assert {r[:4] for r in rows} == expected
        assert len(rows) == len(expected)
        assert all((r[4] == 0) == (r[5] is None) for r in rows)
        assert any(target[r[0]][0] is not None and r[4] == 0 for r in rows)


def test_external_rows_rounding_and_zero_eligible():
    case = {"minimum": "8", "margin": 0.25, "selected": ["A", "B", "C"], "first": "x", "second": "y", "feature": "M"}
    rows = []
    for who, n, v in [("a", "8", 1), ("b", 7, 1), ("c", 0, None), ("d", 9, 0)]:
        for site in case["selected"]:
            rows.append([who, "x", site, "M", n if site == "A" else 15, v if site == "A" else 0])
            rows.append([who, "y", site, "M", 30, 0])
    assert _reference(case, rows) == {
        "a": (Decimal("0.3333"), "higher"),
        "b": (None, "insufficient"),
        "c": (None, "insufficient"),
        "d": (Decimal(0), "within"),
    }
    assert grade_rows(case, _gold(case), rows)["solve"]
    almost = grade_rows(case, _gold(case).replace(", 4)", ", 5)"), rows)
    assert almost["executed"] and almost["qc"] and almost["decision"]
    assert not almost["difference"] and not almost["solve"]
    assert not grade_rows(case, _gold(case).replace("MIN(n)", "AVG(n)"), rows)["qc"]


def test_shape_and_decision_are_separate_from_arithmetic():
    case = next(cases())
    query = _gold(case)
    wrong = grade(case, query.replace("WHEN d >", "WHEN d >="))
    assert wrong["difference"] and not wrong["decision"] and not wrong["solve"]
    for sql in (
        query.replace("subject DESC", "subject DESC LIMIT 23"),
        "SELECT * FROM eeg",
        "SELECT subject,0,0 FROM eeg",
    ):
        score = grade(case, sql)
        assert score["executed"] and not score["shape"] and not score["solve"]


@pytest.mark.parametrize(
    "sql",
    [
        None,
        "sql: SELECT 1",
        "```sql\nSELECT 1\n```",
        "SELECT 1; SELECT 2",
        "PRAGMA database_list",
        "WITH t AS (SELECT 1) DELETE FROM eeg",
        "SELECT name FROM sqlite_schema",
        "SELECT random()",
        "SELECT zeroblob(4)",
        "SELECT " + "1+" * 90 + "0",
        "SELECT '" + "x" * 8192 + "'",
        "WITH RECURSIVE t(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM t) SELECT x FROM t",
        "SELECT COUNT(*) FROM eeg a CROSS JOIN eeg b CROSS JOIN eeg c",
    ],
)
def test_limits_and_authorizer_fail_closed(sql):
    assert not any(grade(next(cases()), sql).values())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
