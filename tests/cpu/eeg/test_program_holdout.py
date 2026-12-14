"""Check paired design and recover each scoring choice independently from the visible request."""

import re
from collections import Counter
from itertools import batched

import pytest

from projects.eeg.lab.program_holdout import cases


def test_seed_and_identity():
    rows = list(cases())
    assert rows == list(cases(seed=312729))
    assert [r["question"] for r in rows] != [r["question"] for r in cases(seed=312730)]
    assert len(rows) == len({r["id"] for r in rows}) == len({r["question"] for r in rows}) == 96
    assert Counter(r["pair"] for r in rows) == {f"prog-312729-{i:02d}": 2 for i in range(48)}


@pytest.mark.parametrize("seed", [312729, 0, 731])
def test_one_change_per_pair(seed):
    changes = Counter()
    rows = list(cases(seed))
    for a, b in batched(rows, 2):
        assert a["pair"] == b["pair"]
        assert [a["id"], b["id"]] == [a["pair"] + "-0", a["pair"] + "-1"]
        assert a["question"] != b["question"]
        diff = tuple(sorted(k for k in a if a[k] != b[k] and k not in {"id", "question"}))
        changes[diff] += 1
        if diff == ("selected",):
            assert len(set(a["selected"]) ^ set(b["selected"])) == 2
        if diff == ("first", "second"):
            assert (a["first"], a["second"]) == (b["second"], b["first"])
    assert changes == {("first", "second"): 12, ("selected",): 12, ("feature",): 12, ("minimum",): 12}
    assert Counter(len(r["selected"]) for r in rows) == {1: 32, 2: 32, 3: 32}
    assert Counter(r["features"].index(r["feature"]) for r in rows) == {0: 32, 1: 32, 2: 32}


@pytest.mark.parametrize("seed", [312729, 0, 731])
def test_request_round_trip(seed):
    orders = Counter()
    for r in cases(seed):
        assert set(r) == {
            "id",
            "pair",
            "question",
            "conditions",
            "sites",
            "features",
            "first",
            "second",
            "selected",
            "feature",
            "minimum",
            "margin",
        }
        text = r["question"]
        assert text.isascii() and not re.search(r"\b(?:SELECT|WITH|FROM eeg)\b", text, re.I)
        key = dict(re.findall(r"\b([KEM]\d\d) for (.+?)(?=,| and |\.)", text))
        assert len(key) == len(set(key.values())) == 9
        for prefix, field, size in (("K", "conditions", 2), ("E", "sites", 4), ("M", "features", 3)):
            assert len(r[field]) == size
            assert re.findall(rf"\b{prefix}\d\d\b", text) == r[field]

        target, electrodes = re.search(r"For each subject, use (.+?) at (.+?) only\.", text).groups()
        assert key[r["feature"]] == target
        assert [key[s] for s in r["selected"]] == re.split(", | and ", electrodes)
        assert len(set(r["selected"])) == len(r["selected"])
        assert type(r["minimum"]) is int and r["minimum"] > 0
        assert re.search(rf"(?:at least|fewer than) {r['minimum']} ", text)
        assert re.fullmatch(r"0\.\d\d", r["margin"])
        assert re.search(rf"margin (?:of|to) {re.escape(r['margin'])}\.", text)

        assert {r["first"], r["second"]} == set(r["conditions"])
        positive, negative = key[r["first"]], key[r["second"]]
        phrases = (
            f"for {positive} minus {negative}.",
            f"Subtract the value for {negative} from the value for {positive}.",
            f"{positive} as the test condition and {negative} as the baseline. Take test minus baseline.",
            f"The reference is {negative}. How far above or below that reference is the value for {positive}?",
        )
        (style,) = [i for i, phrase in enumerate(phrases) if phrase in text]
        orders[style, r["conditions"].index(r["first"])] += 1
    assert orders == {(style, position): 12 for style in range(4) for position in range(2)}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
