"""The no-failure control must stay paired with every original example."""

import json
from collections import Counter
from hashlib import sha256

import pytest

from projects.eeg.lab import ablation, overlap, synthesis
from projects.eeg.lab.panels import digest
from projects.eeg.lab.task import encode, grade, messages


def test_only_required_failing_training_counts_change():
    counts = Counter()
    for source, control in zip(synthesis.examples(), ablation.examples(), strict=True):
        split, case, chat = source
        part, adjusted, revised = control
        counts[split] += 1
        if split == "validation":
            assert control == source
            continue
        failed = []
        for i, row in enumerate(case["rows"], 1):
            if (
                row["site"] in case["sites"]
                and row["feature"] == case["feature"]
                and row["condition"] in (case["first"], case["second"])
                and row["n"] < case["minimum"]
            ):
                failed.append(i)
                assert adjusted["rows"][i - 1] == row | {"n": case["minimum"]}
            else:
                assert adjusted["rows"][i - 1] == row
        assert split == part and case == adjusted | {"rows": case["rows"]}
        assert len(case["rows"]) == len(adjusted["rows"])
        assert chat[0] == revised[0]
        assert messages(adjusted)[1] == revised[1]
        assert grade(adjusted, revised[-1]["content"])["solve"]
        assert json.loads(revised[-1]["content"])["failed"] == []
        if failed:
            counts["changed"] += 1
            counts["cells"] += len(failed)
            assert json.loads(chat[-1]["content"])["failed"] == failed
            assert not grade(adjusted, chat[-1]["content"])["solve"]
        else:
            assert control == source
    assert counts == {"train": 1024, "validation": 64, "changed": 312, "cells": 412}


def test_export_and_overlap_use_same_source(tmp_path):
    ablation.export(tmp_path / "control")
    synthesis.export(tmp_path / "ordinary")
    train = (tmp_path / "control/train.jsonl").read_bytes()
    assert sha256(train).hexdigest() == "782ff843b188b18d1447859a49dac8434fb73fd6ad77c77db7c8a77b055f99e4"
    assert (tmp_path / "control/validation.jsonl").read_bytes() == (
        tmp_path / "ordinary/validation.jsonl"
    ).read_bytes()
    panel = next(
        c for (s, c, _), (_, old, _) in zip(ablation.examples(), synthesis.examples(), strict=True) if c != old
    )
    (tmp_path / "example.jsonl").write_text(encode(panel) + "\n")
    (tmp_path / "panels.json").write_text(encode({"example": {"n": 1, "sha256": digest([panel])}}))
    control = overlap.audit(tmp_path, source=ablation.examples)
    assert control["regenerated_exports"]["train"]["sha256"] == sha256(train).hexdigest()
    assert control["panels"]["example"]["families"][panel["family"]]["train"]["exact"]["input"] == 1
    original = overlap.audit(tmp_path)
    assert original["panels"]["example"]["families"][panel["family"]]["train"]["exact"]["input"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
