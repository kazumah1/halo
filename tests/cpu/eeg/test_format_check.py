"""Checks for final-line diagnostic scoring."""

import pytest

from projects.eeg.transfer_study.format_check import grade, questions


def test_final_line_only():
    reply = {"finish_reason": "stop", "message": {"content": "First guess 2.\nFINAL=3"}}
    assert grade(reply, "3")
    assert not grade(reply, "2")
    assert not grade(reply | {"finish_reason": "length"}, "3")
    reply["message"]["content"] = "FINAL=3\nI may be wrong"
    assert not grade(reply, "3")
    assert not grade({"finish_reason": "stop", "message": {"content": None}}, "3")


def test_codes_use_requested_positions():
    cases = list(questions())
    assert len({p for _, p, _ in cases}) == 64
    for kind, prompt, expected in cases:
        if kind == "instructions":
            codes = prompt.split()[-6:]
            assert expected == "/".join([codes[-1], codes[2], codes[0]])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
