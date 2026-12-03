"""The matched base-versus-trained statistics: paired difference, bootstraps, exact sign test, section 4 metrics and
the refusals of runs that do not cover the cohort evenly."""

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest

from projects.eeg.evaluation.matched_comparison import (
    _pooled,
    compare,
    episode_outcome,
    exact_sign_test,
    paired_difference,
    section4_metrics,
)


def _call(index, name, arguments):
    return {"id": f"c{index}", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _row(task_id, success, status=None, errors=0, truncated=False, nudged=False):
    messages = []
    for index in range(errors):
        messages += [
            {"role": "assistant", "tool_calls": [_call(index, "commit_plan", {})]},
            {"role": "tool", "tool_call_id": f"c{index}", "content": "Error: refused"},
        ]
    if status is not None:
        call = _call(99, "submit_result", {"submission": {"status": status}})
        messages += [
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c99", "content": '{"recorded": true}'},
        ]
    return {
        "type": "episode",
        "id": task_id,
        "success": success,
        "truncated": truncated,
        "messages": messages,
        "info": {"eeg_submission_nudged": True} if nudged else {},
    }


def _sample(success, submitted="ok", tool_calls=3, invalid=0, truncated=False, nudged=False):
    return {
        "success": success,
        "submitted": submitted,
        "tool_calls": tool_calls,
        "invalid_tool_calls": invalid,
        "truncated": truncated,
        "nudged": nudged,
    }


def _cases(*specs):
    return {t: {"family": f, "wording": "seconds", "recording": r, "expected": e} for t, f, r, e in specs}


def test_episode_outcome_reads_the_recorded_submission_and_errors():
    outcome = episode_outcome(_row("a", True, status="abstain", errors=2))
    assert outcome == {
        "success": True,
        "submitted": "abstain",
        "tool_calls": 3,
        "invalid_tool_calls": 2,
        "truncated": False,
        "nudged": False,
    }
    assert episode_outcome(_row("c", True, status="ok", nudged=True))["nudged"] is True
    assert episode_outcome(_row("b", False))["submitted"] is None


def test_a_refused_submission_is_not_counted_as_submitted():
    row = _row("a", False)
    call = _call(7, "submit_result", {"submission": {"status": "ok"}})
    row["messages"] += [
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c7", "content": "Error: Result unrecorded."},
    ]
    assert episode_outcome(row)["submitted"] is None


def test_paired_difference_is_the_mean_and_is_seeded():
    diffs = {"a": 1.0, "b": 0.0, "c": 1.0, "d": -1.0}
    clusters = {t: t for t in diffs}
    first = paired_difference(diffs, clusters, seed=3, draws=2000)
    assert first["mean_difference"] == pytest.approx(0.25)
    assert first == paired_difference(diffs, clusters, seed=3, draws=2000)
    low, high = first["case_bootstrap_interval"]
    assert low < 0.25 < high


def test_clustering_by_recording_widens_the_interval_when_paired_cases_move_together():
    # Twenty recordings, two requests each; both requests of a recording gain or both stay level.
    diffs, clusters = {}, {}
    for recording in range(20):
        for request in range(2):
            task = f"r{recording}-{request}"
            diffs[task] = 1.0 if recording < 8 else 0.0
            clusters[task] = f"r{recording}"
    report = paired_difference(diffs, clusters, seed=0, draws=20_000)
    assert report["recordings"] == 20 and report["cases"] == 40
    case_width = np.diff(report["case_bootstrap_interval"])[0]
    recording_width = np.diff(report["recording_bootstrap_interval"])[0]
    assert recording_width > 1.2 * case_width


@pytest.mark.parametrize(("gains", "losses", "p"), [(0, 0, 1.0), (1, 1, 1.0), (5, 0, 2 / 32), (20, 2, None)])
def test_exact_sign_test_matches_the_binomial_tail(gains, losses, p):
    n = gains + losses
    expected = p if p is not None else min(1.0, 2 * sum(math.comb(n, k) for k in range(losses + 1)) / 2**n)
    assert exact_sign_test(gains, losses) == pytest.approx(expected)
    assert exact_sign_test(gains, losses) == exact_sign_test(losses, gains)


def test_section4_metrics_separate_answerable_and_abstention_cases():
    cases = _cases(("a", "f", "r1", "answerable"), ("b", "f", "r2", "bad_channels"))
    pooled = {
        "a": [_sample(True), _sample(False, submitted="abstain", invalid=1)],
        "b": [_sample(True, submitted="abstain"), _sample(False, submitted=None, truncated=True)],
    }
    metrics = section4_metrics(pooled, cases, ["a", "b"])
    assert metrics["episodes"] == 4
    assert metrics["answerable_accuracy"]["rate"] == 0.5
    assert metrics["legitimate_abstention_accuracy"]["rate"] == 0.5
    assert metrics["false_abstention_rate"] == {"count": 1, "of": 2, "rate": 0.5}
    assert metrics["invalid_tool_rate"] == {"count": 1, "of": 12, "rate": 1 / 12}
    assert metrics["truncations"] == 1


def test_compare_averages_seeds_per_case_before_pairing():
    cases = _cases(("a", "f1", "r1", "answerable"), ("b", "f1", "r1", "answerable"), ("c", "f2", "r2", "qc"))
    base = {"a": [_sample(False)], "b": [_sample(True)], "c": [_sample(False)]}
    trained = {
        "a": [_sample(True), _sample(True), _sample(False)],
        "b": [_sample(True), _sample(True), _sample(True)],
        "c": [_sample(False), _sample(False), _sample(False)],
    }
    report = compare(base, trained, cases, seed=0, draws=500)
    primary = report["primary"]
    assert primary["mean_difference"] == pytest.approx((2 / 3) / 3)
    assert (primary["cases_gained"], primary["cases_lost"]) == (1, 0)
    assert report["samples_per_case"] == {"base": 1, "trained": 3}
    assert report["groups"]["family=f1"]["cases"] == 2
    assert report["groups"]["expected=qc"]["trained"]["episodes"] == 3


def _write_run(path, rows):
    path.write_bytes(gzip.compress("\n".join(json.dumps(r) for r in rows).encode()))
    return path


def test_pooling_refuses_a_run_that_misses_a_case_or_samples_unevenly(tmp_path):
    cases = _cases(("a", "f", "r1", "answerable"), ("b", "f", "r2", "answerable"))
    first = _write_run(tmp_path / "s1.jsonl.gz", [{"type": "meta"}, _row("a", True), _row("b", False)])
    assert {t: len(s) for t, s in _pooled([first], cases).items()} == {"a": 1, "b": 1}
    partial = _write_run(tmp_path / "s2.jsonl.gz", [_row("a", True)])
    with pytest.raises(ValueError, match="unequal samples"):
        _pooled([first, partial], cases)
    with pytest.raises(ValueError, match="run covers 1 tasks, cohort has 2"):
        _pooled([partial], cases)


def test_a_nudged_success_counts_as_primary_success_only():
    cases = _cases(("a", "f", "r1", "answerable"), ("b", "f", "r2", "answerable"))
    base = {"a": [_sample(True)], "b": [_sample(True)]}
    trained = {"a": [_sample(True, nudged=True)], "b": [_sample(True)]}
    report = compare(base, trained, cases, draws=200)
    assert report["primary"]["mean_difference"] == 0.0
    assert (report["without_nudge"]["cases_gained"], report["without_nudge"]["cases_lost"]) == (0, 1)
    metrics = report["groups"]["all"]["trained"]
    assert metrics["nudged"] == 1
    assert metrics["success_without_nudge"] == {"count": 1, "of": 2, "rate": 0.5}


def test_nudge_metrics_are_omitted_when_outcomes_do_not_record_the_nudge():
    cases = _cases(("a", "f", "r1", "answerable"))
    legacy = {key: value for key, value in _sample(True).items() if key != "nudged"}
    report = compare({"a": [legacy]}, {"a": [_sample(True)]}, cases, draws=50)
    assert "without_nudge" not in report
    assert "nudged" not in report["groups"]["all"]["base"]
    assert report["groups"]["all"]["trained"]["nudged"] == 0


ARCHIVES = Path(__file__).resolve().parents[3] / "agent-docs/eeg/development/runs"


def _archived(version, cohort):
    path = ARCHIVES / f"spectral-native-{version}-hf-2026-12-02/{cohort}-trajectories.jsonl.gz"
    with gzip.open(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    return {row["id"]: [episode_outcome(row)] for row in rows if row.get("type") == "episode"}


@pytest.mark.skipif(not ARCHIVES.is_dir(), reason="Archived development trajectories are required for this comparison")
@pytest.mark.parametrize(
    ("cohort", "primary", "without_nudge"),
    [("original", (8, 3), (3, 16)), ("pairs", (12, 6), (6, 13))],
)
def test_archived_v3_to_v4_gain_reverses_without_the_nudge(cohort, primary, without_nudge):
    """The served v3 and v4 base runs: v4 solves more overall, and fewer without the submission nudge."""
    base, trained = _archived("v3", cohort), _archived("v4", cohort)
    cases = _cases(*((t, "alpha", t, "answerable") for t in base))
    report = compare(base, trained, cases, draws=200)
    assert (report["primary"]["cases_gained"], report["primary"]["cases_lost"]) == primary
    assert (report["without_nudge"]["cases_gained"], report["without_nudge"]["cases_lost"]) == without_nudge


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
