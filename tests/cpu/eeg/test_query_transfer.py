"""The interface tests use synthetic prompts. Run the SQL controls in isolated offline Docker."""

import json
from decimal import Decimal

import pytest

from projects.eeg.lab import query_transfer as q


@pytest.mark.parametrize("mode", q.MODES)
def test_transfer_design_locks_every_pair_and_inventory(mode):
    pairs, jobs = q._locked(mode)
    assert len(jobs) == 128
    cases = q.notes_study.cases(pairs)
    for arm, records in (("base", jobs[:64]), ("varied", jobs[64:])):
        for case, (key, body) in zip(cases, records, strict=True):
            assert key == q.program_run.key(case, arm, 1, body) | {"group": "sql"}
            assert body["seed"] == 1042 and body["max_new_tokens"] == 768
            system, question = body["messages"]
            assert question["content"].startswith(q.confirm.study.chat(case, "dictionary")[1]["content"])
            if mode == "summary":
                assert "Table eeg(" in system["content"]
                assert "mean signed difference" in question["content"]
            else:
                assert "Table readings(" in system["content"]
                assert "Table eeg(" not in system["content"]


def test_reference_summary_handles_insufficient_and_averages_by_subject():
    case = {"feature": "P", "first": "A", "second": "B", "selected": ["X"], "minimum": 12, "margin": "0.20"}
    rows = []
    for who, n, first, second in [("s1", 12, 2, 1), ("s2", 48, 10, 7), ("s3", 11, 20, 10), ("s4", 13, 0.8, 1)]:
        rows.extend([(who, "A", "X", "P", n, first), (who, "B", "X", "P", 48, second)])
    assert q._expected("summary", case, rows) == {
        "higher": (2, Decimal("2")),
        "insufficient": (1, None),
        "within": (1, Decimal("-0.2")),
    }
    assert q._equal(1.00005, Decimal("1"), Decimal("0.00005"))
    assert not q._equal(1.00006, Decimal("1"), Decimal("0.00005"))


def test_responses_cannot_be_used_with_the_other_interface(tmp_path):
    saved = tmp_path / "mismatch.jsonl"
    key, _ = q.design("renamed")[1][0]
    saved.write_text(json.dumps(key | {"text": "", "finish": "stop"}) + "\n")
    with pytest.raises(ValueError, match="Response key mismatch"):
        q.score("summary", saved)


@pytest.mark.parametrize("mode", q.MODES)
def test_all_gold_and_swapped_controls(mode):
    assert q.audit(mode) == {"gold": 64, "swapped": 0, "requests": 64}


@pytest.mark.parametrize("mode", q.MODES)
def test_wrong_shape_rejected(mode):
    case = q.notes_study.cases(q.design(mode)[0])[0]
    assert q.grade(mode, case, "SELECT 1") == {"executed": True, "shape": False, "solve": False}
    assert not q.grade(mode, case, "SELECT name FROM sqlite_master")["executed"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
