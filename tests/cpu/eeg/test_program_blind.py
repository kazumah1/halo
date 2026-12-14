import json
from collections import Counter
from hashlib import sha256
from itertools import batched

import pytest

from projects.eeg.lab import program_blind, program_grade

_DIGEST = "d1157116b454c6f02af00d28743ec7ea53aebd27bccdafa44d8a1c1f9921f605"


def test_named_panel_is_frozen():
    data = list(program_blind.cases())
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    assert sha256(raw).hexdigest() == _DIGEST
    assert data == list(program_blind.cases(485316))
    fresh = list(program_blind.cases(485317))
    assert [r["question"] for r in fresh] != [r["question"] for r in data]


def test_named_panel_design():
    for seed in (485316, 485317, 0, 31):
        data = list(program_blind.cases(seed))
        assert len(data) == len({row["id"] for row in data}) == len({row["question"] for row in data}) == 96
        assert Counter(len(row["selected"]) for row in data) == {1: 32, 2: 32, 3: 32}
        edits = Counter()
        studies = Counter()
        for a, b in batched(data, 2):
            assert a["pair"] == b["pair"]
            assert a["question"] != b["question"]
            edit = tuple(sorted(k for k in a if k not in {"id", "question"} and a[k] != b[k]))
            edits[edit] += 1
            if edit == ("selected",):
                assert len(set(a["selected"]) ^ set(b["selected"])) == 2
            if edit == ("first", "second"):
                assert (a["first"], a["second"]) == (b["second"], b["first"])
            for row in (a, b):
                text = row["question"]
                (study,) = [s.name for s in program_blind._STUDIES if s.name in text]
                studies[study, edit] += 1
                assert {row["first"], row["second"]} == set(row["conditions"])
                assert set(row["selected"]) < set(row["sites"])
                assert row["feature"] in row["features"]
                for label in (
                    *row["conditions"],
                    *row["selected"],
                    row["feature"],
                    row["margin"],
                    str(row["minimum"]),
                ):
                    assert label in text
                assert row["id"] not in text
        assert edits == {("first", "second"): 12, ("selected",): 12, ("feature",): 12, ("minimum",): 12}
        assert len(studies) == 16 and set(studies.values()) == {6}


def test_each_edit_changes_the_expected_report_on_both_databases():
    for a, b in batched(program_blind.cases(), 2):
        for left, right in zip(program_grade.cohorts(a), program_grade.cohorts(b), strict=True):
            assert left == right
            first = program_grade._reference(a, left)
            second = program_grade._reference(b, right)
            assert first.keys() == second.keys()
            assert sum(first[who] != second[who] for who in first) >= 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
