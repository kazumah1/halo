"""Integrity, pairing and independent arithmetic tests for the EEG table holdout."""

import hashlib
import json
from collections import Counter
from itertools import batched

import pytest

from projects.eeg.lab.holdout import cases


def test_seed_replay_and_unseen_tables():
    initial = cases(543210)
    data = json.dumps(initial, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(data).hexdigest() == "aa7c2c0f109b0c91ae1a1e21e876920834d1de32a8f7555f73f0f7d360825caf"
    fresh = cases(544321)
    for field in ("rows", "question", "pair"):
        before = {json.dumps(case[field], sort_keys=True) for case in initial}
        after = {json.dumps(case[field], sort_keys=True) for case in fresh}
        assert before.isdisjoint(after)
    assert cases(543210) == initial


def test_design_preserves_reserved_combinations(subtests):
    cohort = cases(3713)
    assert len({case["id"] for case in cohort}) == len(cohort) == 144
    assert len({case["pair"] for case in cohort}) == 72
    edits = Counter()
    outcomes = Counter()
    for left, right in batched(cohort, 2):
        with subtests.test(left["pair"]):
            family = left["family"]
            assert left["pair"] == right["pair"]
            assert left["family"] == right["family"]
            assert left["sites"] == right["sites"]
            assert left["rows"] == right["rows"]
            assert left["question"] != right["question"]
            changes = [k for k in ("minimum", "margin", "feature", "first") if left[k] != right[k]]
            assert len(changes) == 1
            edits[family, changes[0]] += 1
            if changes[0] == "first":
                assert (left["first"], left["second"]) == (right["second"], right["first"])
            else:
                assert left["second"] == right["second"]
            for case in (left, right):
                outcomes[family, case["answer"]["decision"]] += 1
                assert set(case["sites"]) == {"erp": {"Cz", "Pz"}, "alpha": {"O1", "O2"}, "mu": {"C3", "C4"}}[family]
                if family == "erp":
                    assert case["feature"] == "300-600ms"
                if family == "alpha":
                    assert f"eyes open as {case['first']}" in case["question"]
                for field in ("minimum", "margin", "feature", "first", "second"):
                    assert str(case[field]) in case["question"]
                assert all(site in case["question"] for site in case["sites"])
    for family in ("erp", "mu", "alpha"):
        assert all(edits[family, k] == 8 for k in ("minimum", "margin", "feature" if family == "alpha" else "first"))
        assert all(outcomes[family, k] == 12 for k in ("higher", "lower", "within", "insufficient"))


def test_integer_oracle_checks_each_hidden_answer(subtests):
    cohort = cases(876)
    assert cohort
    edges = set()
    for case in cohort:
        with subtests.test(case["id"]):
            rows = case["rows"]
            assert len({(r["condition"], r["site"], r["feature"]) for r in rows}) == len(rows) == 12
            failed = []
            total = 0
            selected = 0
            for pos, r in enumerate(rows, 1):
                if r["site"] not in case["sites"] or r["feature"] != case["feature"]:
                    continue
                selected += 1
                assert r["condition"] in (case["first"], case["second"])
                if r["n"] < case["minimum"]:
                    failed.append(pos)
                total += round(r["value"] * 10) * (1 if r["condition"] == case["first"] else -1)
            assert selected == 4
            margin = round(case["margin"] * 20)
            if failed:
                assert case["answer"] == {"failed": failed, "difference": None, "decision": "insufficient"}
            else:
                edges.add(abs(total) - margin)
                decision = "within" if abs(total) <= margin else "higher" if total > 0 else "lower"
                assert case["answer"] == {"failed": [], "difference": total / 20, "decision": decision}
    assert {-1, 0, 1} <= edges


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
