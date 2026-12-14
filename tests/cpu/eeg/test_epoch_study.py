"""Exercise the locked synthetic trial experiment using only scripted queries."""

import json
from collections import Counter

import pytest

from projects.eeg.lab import epoch_study as study


def test_locked_arms_and_hidden_composition():
    pairs, _, requests = study.locked()
    assert Counter((c["metric"], c["summary"]) for pair in pairs for c in pair) == {
        ("erp", "mean"): 16,
        ("erp", "peak"): 16,
        ("power", "mean"): 16,
        ("power", "peak"): 16,
    }
    assert len(requests) == 192
    for plain, demo, tuned in zip(requests[:64], requests[64:128], requests[128:], strict=True):
        assert plain[1] == tuned[1]
        assert demo[1]["messages"][-1] == plain[1]["messages"][0]
        assert len(demo[1]["messages"]) == 7
    assert study.audit() == {"gold": 64, "training_and_validation": 1088, "swapped": 0, "prompt_overlap": 0}


def test_missing_duplicate_and_invalid_rows_are_wrong():
    pair = study.locked()[0][0]
    table = study.tables(0, pair)[0]
    sql = study.trial.gold(pair[0])
    assert study.correct(sql, pair[0], table)
    for change in [" LIMIT 1", " UNION ALL SELECT person, NULL FROM epochs", "; SELECT 1"]:
        assert not study.correct(sql + change, pair[0], table)


def test_score_counts_both_sides_and_detects_truncation(tmp_path):
    pairs, _, requests = study.locked()
    lines = []
    for key, _ in requests:
        i, j = map(int, key["id"].split("-"))
        lines.append(
            json.dumps(key | {"text": study.trial.gold(pairs[i][j]), "finish": "length" if not lines else "stop"})
        )
    path = tmp_path / "answers.jsonl"
    path.write_text("\n".join(lines))
    result = study.score(path)
    assert result["base"]["complete"] == 31
    assert result["base"]["requests"] == 63
    assert result["varied"]["complete"] == 32
    path.write_text("\n".join(lines[:-1]))
    with pytest.raises(ValueError):
        study.score(path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
