"""The general check scores original choice identities after reordering."""

import pytest

from projects.eeg.halo.forced_choice import LETTERS, decode, payload, summarize


def test_rotation_preserves_the_correct_content():
    item = {"prompt": "Pick a tree.", "choices": ["oak", "rain", "air", "stone"], "answer": 0}
    for offset in (0, 2):
        request = payload(item, offset, "test")
        assert "answer" not in request
        assert request["max_tokens"] == 1
        for i, choice in enumerate(item["choices"]):
            label = LETTERS[(i - offset) % 4]
            assert f"{label}. {choice}" in request["messages"][-1]["content"]
            assert decode(label, offset) == i
    with pytest.raises(ValueError):
        decode("A or B", 0)


def test_both_orders_require_the_same_question():
    rows = [{"subject": "example", "answer": 0}] * 2
    totals = summarize(rows, [[0, 0, 1, 0], [1, 2, 0, 2]])["all"]
    assert totals["original"]["base"] == totals["rotated"]["base"] == 1
    assert totals["both"] == {"base": 0, "trained": 1, "gains": 1, "losses": 0}
    assert totals["consistent_choice"] == {"base": 0, "trained": 2}
    with pytest.raises(ValueError):
        summarize(rows, [[0, 0, 0, 0]])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
