"""Check overlap definitions, frozen findings and sensitivity to the paired edit."""

import json
from itertools import islice
from pathlib import Path

import pytest

from projects.eeg.lab import program_audit, program_holdout


def test_overlap_distinguishes_question_and_sql_reuse():
    base = next(program_holdout.cases())
    first = base | {"question": "Read site A01, use 0.25.", "selected": ["A01", "A02"]}
    second = first | {"question": "READ site A01 use 0.25!", "selected": ["A02", "A01"]}
    third = second | {"question": "Read site B99 use 0.27", "margin": "0.27"}
    profiles = [program_audit._profile(x) for x in (first, second, third)]
    comparison = program_audit._overlap(profiles, profiles)
    assert comparison["comparisons"] == 3
    assert comparison["exact"] == comparison["sql"] == 0
    assert comparison["normalized"] == comparison["protocol"] == 1
    assert comparison["masked"] == comparison["sql_shape"] == 3
    assert comparison["trigrams"]["jaccard_ge_0.80"] == 1
    assert comparison["char5"]["jaccard_ge_0.80"] == 3
    assert program_audit._overlap(profiles[:1], profiles[:1])["exact"] == 1


def test_similarity_threshold_inclusive():
    left = [{"id": "left", "test": set("abcd")}]
    right = [{"id": "pass", "test": set("abcde")}, {"id": "fail", "test": set("abcdef")}]
    assert program_audit._similarity(left, right, "test") == {
        "jaccard_ge_0.80": 1,
        "max_jaccard": 0.8,
        "closest_ids": ["left", "pass"],
    }


def test_trusted_control_checks_both_directions():
    first, second, other = islice(program_holdout.cases(), 3)
    assert program_audit._control([first, second])["solve"] == 2
    assert program_audit._control([first, second], swapped=True)["solve"] == 0
    with pytest.raises(ValueError, match="adjacent"):
        program_audit._control([first, other], swapped=True)


def test_recorded_controls_and_overlap_are_bound_to_lock():
    directory = Path(__file__).resolve().parents[3] / "agent-docs/eeg/transfer-study"
    result = json.loads((directory / "program-audit.json").read_text())
    lock = json.loads((directory / "program-lock.json").read_text())
    assert result["hashes"] == {key: lock[key] for key in ("training", "cases", "external", "prompts")}
    assert result["overlap"]["train/validation"]["sql"] == 1
    for name in ("synthetic", "visual", "auditory", "motor"):
        control = result["controls"][name]
        assert control["reference"]["solve"] == control["requests"]
        assert control["opposite"]["solve"] == 0
        for split in ("train", "validation", "demo"):
            comparison = result["overlap"][f"{split}/{name}"]
            assert comparison["exact"] == comparison["normalized"] == comparison["protocol"] == 0
            assert comparison["char5"]["jaccard_ge_0.80"] == comparison["trigrams"]["jaccard_ge_0.80"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
