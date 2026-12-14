"""Validate the mixed training examples and all context counterfactuals."""

import json
from collections import Counter

import pytest

from projects.eeg.lab import paired_context as study
from projects.eeg.lab import paired_tasks


def test_mixed_fit():
    counts = Counter()
    for i, (split, spec, chat) in enumerate(study.paired_context_fit.examples()):
        if spec["report"] == "other":
            assert split == "train"
            counts["other"] += 1
            continue
        counts[split] += 1
        for name in ("first", "second"):
            assert spec[name] in chat[0]["content"]
        assert study.paired_grade.correct(chat[-1]["content"], spec, study.epoch_tasks.rows(spec, i))
    assert counts == {"train": 896, "test": 64, "other": 128}


def test_contrast_and_context():
    assert study.freeze() == json.loads(study.LOCK.read_bytes())
    assert len(study.requests(True)) == 528
    names = {
        s[k].casefold()
        for _, s, _ in study.paired_context_fit.examples()
        if s["report"] != "other"
        for k in ("first", "second")
    }
    for i in range(32):
        spec, plain = study.design()[f"{i}-0-0"]
        assert not {spec["first"].casefold(), spec["second"].casefold()} & names
        assert study.classify(i, paired_tasks.gold(spec)) == "ok"
        assert study.classify(i, paired_tasks.gold(paired_tasks.opposite(spec))) == "reverse"
        for extra in (0, 1):
            for order in (0, 1):
                other, prompt = study.design()[f"{i}-{extra}-{order}"]
                assert other == spec
                assert (plain == prompt) == (extra == order == 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
