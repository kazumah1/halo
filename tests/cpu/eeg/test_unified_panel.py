"""Verify held-out tasks, reference SQL and pairing."""

import json

import pytest

from projects.eeg.lab import paired_tasks, unified_fit
from projects.eeg.lab import unified_panel as p


def test_names_and_phrases():
    assert p.freeze() == json.loads(p.LOCK.read_bytes())
    assert len(p.clusters()) == 16
    assert len(p.requests()) == 1728
    names = {
        s[k].casefold() for _, s, _ in unified_fit.examples() if s["report"] != "other" for k in ("first", "second")
    }
    labels = {r[k].casefold() for r in json.loads(p.VOICE.read_bytes()) for k in ("first", "second")}
    assert len(labels) == 96
    assert not names.intersection(labels)


def test_gold_and_opposite():
    for key, (spec, prompt) in p.design().items():
        i, r, d, o = key.split("-")
        assert p.grade(int(i), r, d, paired_tasks.gold(spec)) == "ok"
        assert p.grade(int(i), r, d, paired_tasks.gold(paired_tasks.opposite(spec))) == "reverse"
        plain = p.design()[f"{i}-{r}-{d}-2"][1]
        assert prompt.startswith(plain)
        if o != "2":
            assert json.loads(prompt.rsplit(": ", 1)[1]) == [spec["first"], spec["second"]][:: 1 if d == o else -1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
