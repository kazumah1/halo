"""Production spectral tool and replay grader against the independent reference, at ~1e-9 relative.

Skips until the production modules are integrated on this branch.
"""

import numpy as np
import pytest

from projects.eeg.contracts.loading import load_signal
from projects.eeg.contracts.records import AnalysisPlan
from projects.eeg.evaluation.analytic import build_alpha_recording
from projects.eeg.evaluation.cases import boundary_alpha_cases, random_alpha_case, write_public_case
from projects.eeg.reference.adapter import reference_evidence

replay = pytest.importorskip("projects.eeg.grading.replay", reason="production grader not integrated yet")
analysis = pytest.importorskip("projects.eeg.environment.analysis", reason="production tools not integrated yet")


N_RANDOM = 120
RTOL = 1e-9
PROFILES = {"posterior4": (["O1", "O2", "P3", "P4"], 3), "occipital2": (["O1", "O2"], 2)}
PROTOCOL = {"window_samples": 500, "band_bins": [16, 26]}


def _cases(tmp_path):
    rng = np.random.default_rng(20261202)
    out = []
    for k in range(N_RANDOM):
        rec, plan = random_alpha_case(rng)
        out.append((write_public_case(tmp_path, f"rand{k:03d}", rec, "alpha_compare", "audit"), plan))
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0}, channels=("O1", "O2", "P3", "P4"))
    plan = AnalysisPlan(
        protocol_id="alpha_welch_v0",
        roi_profile="posterior4",
        contrast=["eyes_closed", "eyes_open"],
        condition_map=rec.condition_map,
        minimum_count=10,
        apply_supplied_flags=True,
    )
    out.append((write_public_case(tmp_path, "analytic", rec, "alpha_compare", "audit"), plan))
    for name, (rec, plan) in boundary_alpha_cases().items():
        out.append((write_public_case(tmp_path, name, rec, "alpha_compare", "audit"), plan))
    return out


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    root = tmp_path_factory.mktemp("agreement")
    return root, _cases(root)


def _assert_values(got: dict, expected: dict):
    assert got.keys() == expected.keys()
    for label, value in expected.items():
        assert got[label] == pytest.approx(value, rel=RTOL, abs=0)


def test_cases_cover_every_outcome(cases):
    root, items = cases
    reasons = {reference_evidence(c, load_signal(root, c), p, None, "r")[0].abstention_reason for c, p in items}
    assert reasons == {
        None,
        "insufficient_metadata",
        "insufficient_roi_channels",
        "insufficient_clean_windows",
        "unresolvable_band_power",
    }


def test_replay_grader_matches_reference(cases):
    root, items = cases
    for case, plan in items:
        ours, our_values = reference_evidence(case, load_signal(root, case), plan, "p", "r")
        theirs, their_values = replay.replay_alpha(root, case, plan, "p", "r")
        assert theirs == ours, case.task_id
        _assert_values(their_values, our_values)


def test_policy_tool_matches_reference(cases):
    root, items = cases
    for case, plan in items:
        signal = load_signal(root, case)
        ours, our_values = reference_evidence(case, signal, plan, "p", "r")
        channels, minimum = PROFILES[plan.roi_profile]
        eligible, excluded, reason = analysis.inspect_alpha_qc(
            case, signal, channels, minimum, plan.apply_supplied_flags
        )
        if reason is not None:
            assert reason == ours.abstention_reason, case.task_id
            if reason == "insufficient_roi_channels":
                assert (eligible, excluded) == (ours.eligible_channels, ours.excluded_channels), case.task_id
            continue
        assert (eligible, excluded) == (ours.eligible_channels, ours.excluded_channels), case.task_id
        conditions, values, reason = analysis.measure_alpha(case, plan, signal, eligible, PROTOCOL)
        assert reason == ours.abstention_reason, case.task_id
        assert conditions == ours.conditions, case.task_id
        _assert_values(values, our_values)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
