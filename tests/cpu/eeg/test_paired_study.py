"""Check that the list intervention changes neither targets nor labels."""

import json
from collections import Counter

import pytest

from projects.eeg.lab import paired_score, paired_study, paired_tasks


def test_identical_targets_and_disjoint_labels():
    names = set()
    lists = Counter()
    for bare, balanced in zip(paired_tasks.examples("bare"), paired_tasks.examples("balanced"), strict=True):
        split, spec, chat = balanced
        assert bare[:2] == balanced[:2] and bare[2][1] == chat[1]
        assert (spec["metric"], spec["summary"]) != ("power", "peak")
        assert (spec["report"], spec["summary"]) != ("interval", "peak")
        names.update([spec["first"].casefold(), spec["second"].casefold()])
        before, present, labels = chat[0]["content"].partition("\nComplete list of stored condition names: ")
        assert before == bare[2][0]["content"]
        if present:
            assert sorted(json.loads(labels)) == sorted([spec["first"], spec["second"]])
            lists[split, json.loads(labels)[0] == spec["first"]] += 1
    assert lists["train", True] == lists["train", False] == 448
    for _, spec, _ in paired_tasks.evaluation():
        assert not names.intersection([spec["first"].casefold(), spec["second"].casefold()])


def test_locked_reversals_and_inventory():
    paired_study.locked()
    for i in range(32):
        design = paired_study.design()
        a, question = design[f"{i}-person-0-bare"]
        b, reverse = design[f"{i}-person-1-bare"]
        assert b == paired_tasks.opposite(a)
        x, y = a["first"], a["second"]
        assert question.replace(x, "@").replace(y, x).replace("@", y) == reverse
        for direction in (0, 1):
            for report in ("person", *paired_tasks.REPORTS):
                spec, left = design[f"{i}-{report}-{direction}-aligned"]
                other, right = design[f"{i}-{report}-{direction}-opposed"]
                assert spec == other
                assert left.rsplit("\n", 1)[0] == right.rsplit("\n", 1)[0]
                assert left != right


def test_grading_reverse_and_sparse_cases():
    for report in ("person", *paired_tasks.REPORTS):
        spec = paired_study.design()[f"15-{report}-0-aligned"][0]
        sql = paired_tasks.gold(spec)
        assert paired_score.classify(15, report, 0, sql) == "ok"
        assert paired_score.classify(15, report, 1, sql) == "reverse"
        assert paired_score.classify(15, report, 1, "SELECT 1") == "miss"


def test_blocks_require_all_four_and_no_missing_rows():
    data = {key: ["ok"] * 3 for key in paired_study.design()}
    data["0-person-0-opposed"][1] = "reverse"
    data["1-se-1-aligned"][2] = "length"
    counts, scenarios = paired_score._rates(data, 3)
    assert counts["person"]["complete"] == 95
    assert counts["cohort"]["complete"] == 383
    assert counts["cohort_new"]["blocks"] == 120
    assert counts["person_switches"]["ok->reverse"] == 1
    assert scenarios["person"][0] == 2 / 3
    assert scenarios["cohort"][1] == 11 / 12
    del data["2-person-0-bare"]
    with pytest.raises(ValueError, match="Incomplete"):
        paired_score._rates(data, 3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
