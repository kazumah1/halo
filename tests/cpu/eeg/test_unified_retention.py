"""Count paired wins without treating the four models' union as a deployable baseline."""

import pytest

from projects.eeg.lab import unified_retention


def test_paired_overlap():
    def arm(*blocks):
        return {
            "scores": {"all": {"complete": len(blocks)}},
            "passes": list(blocks),
            "per_scenario": [sum(i == j for j, _ in blocks) for i in range(48)],
        }

    x, y, z = (2, 1042), (2, 1043), (38, 1044)
    arms = {name: arm(x) for name in unified_retention.ARMS}
    arms.update(bare=arm(x, y), train42=arm(y, z))
    results = unified_retention.compare({"arms": arms})
    new = results["train42"]
    assert new["comparison"]["any_prior"] == {"retained": 1, "lost": 1, "gained": 1, "neither": 141}
    assert new["comparison"]["every_prior"]["retained"] == 0
    assert new["without_scenario_39"] == 1
    assert new["new_blocks"] == [z]
    assert results["train73"]["lost_blocks"] == [y]
    for broken in (arm(x, x), arm((0, 1041)), arm((48, 1042))):
        with pytest.raises(ValueError, match="Inconsistent"):
            unified_retention.compare({"arms": arms | {"bare": broken}})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
