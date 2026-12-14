from decimal import Decimal

import pytest

from projects.eeg.lab.label_baseline import predict

INVENTORY = {
    "conditions": ["day", "night"],
    "sites": ["A1", "A10", "A2"],
    "features": ["40-90ms", "90-150ms"],
}


def test_exact_labels_numeric_masking_and_direction():
    start = "At A10 and A2, use 40-90ms with 40 trials and 0.50 tolerance. "
    expected = {
        "first": "night",
        "second": "day",
        "feature": "40-90ms",
        "selected": ["A10", "A2"],
        "minimum": 40,
        "margin": Decimal("0.5"),
    }
    for contrast in (
        "Night minus day",
        "Go from day to night",
        "Subtract day from night",
        "Use day as baseline for night",
    ):
        assert predict(start + contrast, INVENTORY) == expected


def test_ambiguous_and_incomplete_requests_abstain():
    start = "At A10 with 40 trials and 0.50 tolerance, compare night to day."
    for ending in ("", " Include 40-90ms and 90-150ms.", " Use 40-90ms, 32 repeats."):
        assert predict(start + ending, INVENTORY) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
