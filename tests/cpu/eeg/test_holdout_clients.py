"""Tie the post hoc aggregate back to the locked holdout without shipping private trajectories."""

import json

import pytest

from projects.eeg.halo.holdout_clients import EVIDENCE, PAIRS, SOURCE, checked


def test_rejects_changed_input(tmp_path):
    path = tmp_path / "pairs.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="original holdout"):
        checked(path, PAIRS)


def test_client_replay_retains_native_results_and_paired_denominators():
    report = json.loads(checked(EVIDENCE / "holdout-report.json", SOURCE))
    replay = json.loads((EVIDENCE / "holdout-clients.json").read_bytes())
    assert replay["post_hoc"] and replay["source_sha256"] == SOURCE and replay["pairs_sha256"] == PAIRS
    counts = replay["counts"]
    assert set(counts) == {"base", "checklist", "trained"}
    for arm, results in counts.items():
        ref = report["comparison"]["arms"][arm]
        assert len(ref["pairs"]) == len(report["repetitions"]) == 3
        for policy, metric in (("native", "success"), ("native_direct", "success_without_nudge")):
            assert results["episodes"][policy] == ref["episodes"][metric]
            assert results["pairs"][policy] == sum(row[metric] for row in ref["pairs"])
        if arm != "trained":
            for policy, comparison in replay["native_trained_minus_client_pairs"][arm].items():
                assert comparison["lineages"] == 72
                diff = counts["trained"]["pairs"]["native"] - results["pairs"][policy]
                assert comparison["mean_difference"] == pytest.approx(diff / 216)
    assert [counts[a]["pairs"]["verbatim_direct"] for a in ("base", "checklist", "trained")] == [31, 200, 169]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
