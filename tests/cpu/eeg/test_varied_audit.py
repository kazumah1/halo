"""Verify the trusted reference controls, label inventories, and overlap report for the follow-up."""

import json
from itertools import islice

import pytest

from projects.eeg.lab import program_audit, program_blind, program_transfer, program_varied, task, varied_audit


def test_inventory_checks_labels_against_both_arms_and_actual_rows(monkeypatch):
    a, b = islice(program_blind.cases(), 2)
    assert varied_audit._inventory([a, b]) == {"pairs": 1, "distinct_inventories": 1}
    with pytest.raises(ValueError, match="inventory changed"):
        varied_audit._inventory([a, b | {"sites": b["sites"][:-1]}])
    with pytest.raises(ValueError, match="absent"):
        varied_audit._inventory([a, b | {"feature": "unknown"}])
    with pytest.raises(ValueError, match="recorded labels"):
        varied_audit._inventory([a | {"rows": []}, b])
    chat = program_transfer.chat

    def leak(c, mode, demo):
        messages = chat(c, mode, demo)
        if mode == "dictionary" and demo:
            messages[-1]["content"] += c["feature"]
        return messages

    monkeypatch.setattr(program_transfer, "chat", leak)
    with pytest.raises(ValueError, match="complete label list"):
        varied_audit._inventory([a, b])


def test_coverage_counts_requested_slots_and_treats_site_order_as_irrelevant():
    first = next(program_blind.cases()) | {"selected": ["Cz", "Pz"], "margin": "0.30"}
    second = first | {"selected": ["Pz", "Cz"], "first": first["second"], "second": first["first"], "margin": "0.3"}
    coverage = varied_audit._coverage(varied_audit._slots([first]), [first, second])
    assert coverage["ordered_conditions"] == {"distinct": 2, "distinct_seen": 1, "requests_seen": 1}
    assert coverage["channel_set"] == coverage["margin"] == {"distinct": 1, "distinct_seen": 1, "requests_seen": 2}


def test_frozen_named_study_and_controls():
    folder = program_transfer.LOCK.parent
    result = json.loads((folder / "varied-audit.json").read_text())
    lock = json.loads(program_transfer.LOCK.read_text())
    assert result["hashes"]["varied"] == lock
    original = json.loads((folder / "program-lock.json").read_text())
    assert all(original[k] == v for k, v in result["hashes"]["original"].items())
    assert task.fingerprint(list(program_varied.examples())) == lock["training"]
    named = list(program_blind.cases(lock["seed"]))
    control = result["controls"]["named"]
    assert varied_audit._inventory(named) == control["inventory"] == {"pairs": 48, "distinct_inventories": 12}
    assert program_audit._control(named) == control["reference"]
    assert program_audit._control(named, swapped=True) == control["opposite"]
    for panel in ("named", "visual", "auditory", "motor"):
        row = result["controls"][panel]
        assert row["inventory"]["pairs"] * 2 == row["requests"]
        assert set(row["reference"].values()) == {row["requests"]}
        assert set(row["opposite"].values()) == {0}
        for split in varied_audit._SUPERVISED:
            stats = result["overlap"][f"{split}/{panel}"]
            assert all(stats[k] == 0 for k in ("exact", "normalized", "masked", "sql", "protocol"))
            assert stats["trigrams"]["jaccard_ge_0.80"] == stats["char5"]["jaccard_ge_0.80"] == 0
    assert result["controls"]["varied_train"]["distinct_queries"] == 1024
    assert result["controls"]["varied_train"]["distinct_protocols"] == 1023
    assert result["overlap"]["original_train/varied_train"]["protocol"] == 3
    assert result["overlap"]["varied_train/varied_validation"]["protocol"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
