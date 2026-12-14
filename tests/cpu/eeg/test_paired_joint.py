"""Check every contrast and the held-out joint questions before inference."""

import json

import pytest

from projects.eeg.lab import paired_context_fit, paired_tasks
from projects.eeg.lab import paired_joint as study


def test_fingerprints_and_names():
    assert study.freeze() == json.loads(study.LOCK.read_bytes())
    assert len(study.requests(True)) == 1536
    assert len(study.requests()) == 768
    names = {
        s[k].casefold()
        for recipes in (paired_context_fit.examples(), paired_tasks.examples("balanced"), study.epoch_tasks.examples())
        for _, s, _ in recipes
        if s.get("report") != "other"
        for k in ("first", "second")
    }
    voice = json.loads(study.VOICE.read_bytes())
    labels = {row[k].casefold() for row in voice for k in ("first", "second")}
    assert len(labels) == 64
    assert not labels.intersection(names)


def test_joint_reference_and_wrong_sign():
    for key, (spec, text) in study.design().items():
        i, report, d, o = key.split("-")
        prefix, inventory = text.rsplit(": ", 1)
        assert json.loads(inventory) == [spec["first"], spec["second"]][:: 1 if d == o else -1]
        assert prefix == study.design()[f"{i}-{report}-{d}-0"][1].rsplit(": ", 1)[0]
        assert study.classify(int(i), report, d, paired_tasks.gold(spec)) == "ok"
        assert study.classify(int(i), report, d, paired_tasks.gold(paired_tasks.opposite(spec))) == "reverse"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
