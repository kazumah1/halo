"""Check the fixed short-answer screen and strict offline grader without model weights."""

import json
from collections import Counter
from datetime import datetime, timedelta
from fractions import Fraction
from math import ceil, comb
from statistics import median

import pytest

from projects.eeg.lab.ministral_general import cases, grade


def test_fixed_balanced_messages_and_separate_targets():
    rows = cases()
    assert Counter(row["category"] for row in rows) == {
        "instruction_following": 12,
        "math": 12,
        "general_knowledge": 12,
        "tool_arguments": 12,
    }
    assert len({row["id"] for row in rows}) == len(rows)
    assert len({row["messages"][0]["content"] for row in rows}) == 1
    assert len({row["messages"][1]["content"] for row in rows}) == len(rows)
    for row in rows:
        assert set(row) == {"id", "category", "messages", "target"}
        assert [m["role"] for m in row["messages"]] == ["system", "user"]
        assert all(set(m) == {"role", "content"} for m in row["messages"])
        assert grade(row, "\n" + row["target"] + "\n")
        assert not grade(row, "")
        assert not grade(row, row["target"] + "\nMore text")
        assert not grade(row, f"```\n{row['target']}\n```")
    assert rows == cases()
    rows[0]["messages"][0]["content"] = "changed"
    assert rows != cases()


def test_math_answers_by_independent_calculation():
    expected = {
        "stock": 7 * 24 - 39,
        "discount": 60 * 85 // 100,
        "fraction": Fraction(2, 3) - Fraction(1, 4),
        "ratio": 72 * 5 // (3 + 5),
        "equation": (-15 - 9) // 4,
        "median": median([16, 8, 11, 4, 23, 6]),
        "time": (datetime(2025, 1, 1, 22, 47) + timedelta(minutes=98)).strftime("%H:%M"),
        "area": 12 * 9 // 2,
        "probability": Fraction(comb(3, 2), 2**3),
        "speed": 45 * 60 // 90,
        "capacity": ceil(73 / 8),
        "growth": f"{(100 - 80) / 80:.0%}",
    }
    assert {row["id"]: row["target"] for row in cases() if row["category"] == "math"} == {
        f"math-{key}": str(value) for key, value in expected.items()
    }


def test_whole_answer_and_case_sensitive_formatting():
    rows = {row["id"]: row for row in cases()}
    assert grade(rows["instruction_following-filter"], "lime/pear/plum")
    assert not grade(rows["instruction_following-filter"], "lime, pear, plum")
    assert grade(rows["general_knowledge-symbol"], "Au")
    assert not grade(rows["general_knowledge-symbol"], "AU")
    assert not grade(rows["math-time"], "0:25")


def test_tool_argument_order_and_types():
    rows = {row["id"]: row for row in cases()}
    target = rows["tool_arguments-search"]
    assert grade(target, '{"archived": false, "limit": 6, "query": "blue moon"}')
    for bad in (
        '{"archived":false,"limit":6,"query":"sun","query":"blue moon"}',
        '{"archived":false,"limit":6,"query":"blue moon","extra":null}',
        '{"archived":false,"limit":6}',
        '{"archived":0,"limit":6,"query":"blue moon"}',
        '{"archived":false,"limit":6.0,"query":"blue moon"}',
        '{"archived":false,"limit":"6","query":"blue moon"}',
        '{"archived":false,"limit":NaN,"query":"blue moon"}',
        json.dumps(target["target"]),
    ):
        assert not grade(target, bad)
    assert not grade(rows["tool_arguments-print"], '{"pages":[5,4,3],"copies":2}')


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
