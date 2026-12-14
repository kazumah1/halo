"""Guards for analyst-level overlap reporting."""

import pytest

from projects.eeg.lab import paired_overlap


def test_span_order_is_independent_of_requested_direction():
    text = "Subtract the Amber cue from the Silver cue."
    forward = {"first": "Amber cue", "second": "Silver cue"}
    backward = {"first": "Silver cue", "second": "Amber cue"}
    x, a = paired_overlap._features(text, forward)
    y, b = paired_overlap._features(text, backward)
    assert x == y == "Subtract the labelone from the labeltwo."
    assert a["direction"] != b["direction"]


def test_rules_and_lists_are_excluded():
    text = 'Rules\n\nA minus B.\nComplete list of stored condition names: ["B","A"]'
    assert paired_overlap._analyst(text) == "A minus B."
    assert paired_overlap._grams("A minus B.") == {("a", "minus", "b")}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
