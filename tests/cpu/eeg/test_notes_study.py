"""Verify follow-up prompts, parser boundaries and equal opportunity across arms."""

from collections import Counter

import pytest

from projects.eeg.lab import notes_study as study


def test_notes_locked_and_balanced():
    pairs = study.load()
    jobs = list(study.jobs(pairs, "first", "second"))
    assert len(jobs) == 1152
    assert Counter(x[0] for x in pairs.values()) == dict.fromkeys(study.program_score.EDITS.values(), 12)
    for i in range(0, len(jobs), 4):
        arms = jobs[i : i + 4]
        assert tuple(k["arm"] for k, _ in arms) == study.ARMS
        assert len({v["messages"][-1]["content"] for _, v in arms}) == 1
        assert [len(v["messages"]) for _, v in arms] == [2, 4, 2, 2]
    next(iter(pairs.values()))[1]["question"] += " changed"
    with pytest.raises(ValueError, match="Different study"):
        next(study.jobs(pairs, "first", "second"))


def test_parser_has_no_labels_selected_by_reference():
    case = study.cases(study.load())[0]
    altered = case | {"first": "X", "second": "Y", "feature": "unused", "selected": ["irrelevant"], "minimum": 1000}
    assert study.scripted(case) == study.scripted(altered)
    assert study.scripted(case | {"question": "Can you run the usual analysis?"}) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
