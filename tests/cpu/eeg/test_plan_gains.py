"""Check matched comparisons of base JSON acceptance and native adapter execution."""

import json

import pytest

from projects.eeg.transfer_study.judge import STUDY
from projects.eeg.transfer_study.plan_gains import paired_counts


@pytest.mark.parametrize(
    "panel,gains,changed,losses",
    [
        ("synthetic", 16, 15, 0),
        ("real", 30, 16, 0),
        ("filtered", 25, 15, 2),
        ("balanced", 58, 39, 1),
        ("blind", 10, 9, 0),
    ],
)
def test_gains(panel, gains, changed, losses):
    results = json.loads((STUDY / "results" / f"{panel}.json").read_bytes())["results"]
    results["base_checklist"]["trials"].reverse()
    counts = paired_counts(results)
    assert counts == {
        "pairs": 120 if panel == "balanced" else 72,
        "gains": gains,
        "gains_with_plan_change": changed,
        "losses": losses,
    }
    results["base_checklist"]["trials"].pop()
    with pytest.raises(ValueError, match="Unmatched"):
        paired_counts(results)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
