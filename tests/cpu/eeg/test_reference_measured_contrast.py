"""compute_spectrum's dB contrast and direction under the committed plan, against the reference and the grader.

Every test runs per spectral contract version and skips where compute_spectrum reports no contrast.
No pair of binary64 powers gives exactly ±0.1 dB through 10·log10 of their ratio, so the boundary test
straddles each threshold by one representable contrast; test_reference_alpha owns the equality case.
"""

import math
from typing import get_args
from uuid import uuid4

import numpy as np
import pytest

from projects.eeg.contracts.loading import load_signal
from projects.eeg.contracts.records import AnalysisPlan, Evidence, Submission, VerifierSpec
from projects.eeg.evaluation.adversarial import build_plan_mutations
from projects.eeg.evaluation.analytic import build_alpha_recording
from projects.eeg.evaluation.cases import boundary_alpha_cases, random_alpha_case, write_public_case
from projects.eeg.reference.adapter import reference_result
from projects.eeg.reference.qc import direction

episode_module = pytest.importorskip(
    "projects.eeg.environment.episode", reason="production episode not integrated yet"
)
replay = pytest.importorskip("projects.eeg.grading.replay", reason="production grader not integrated yet")
spectral_tools = pytest.importorskip(
    "projects.eeg.contracts.spectral_tools", reason="production tool contract not integrated yet"
)
episodes = pytest.importorskip(
    "projects.eeg.evaluation.minimum_pairs_audit", reason="production episode not integrated yet"
)

N_RANDOM = 40
RTOL = 1e-9
ROI = ("O1", "O2", "P3", "P4")
CONTRAST_FIELDS = ("contrast_value", "contrast_unit", "direction")
QC_ABSTENTIONS = {"insufficient_metadata", "insufficient_roi_channels"}
MEASURED_ABSTENTIONS = {"insufficient_clean_windows", "unresolvable_band_power"}
QC_FIELDS_MUTATIONS = {"unrequested_roi", "supplied_flags_flipped"}
EVIDENCE_FIELDS_BEFORE_CONTRAST = {
    "task_id",
    "input_digest",
    "plan_id",
    "receipt_id",
    "eligible_channels",
    "excluded_channels",
    "conditions",
    "abstention_reason",
}
BOUNDARY_SCALES = (0.37, 1.0, 2.0, 3.0, 5.0, 12.5, 41.0)
BOUNDARY_REACH_DB = 2e-15
DIRECTIONS = {"first_higher", "second_higher", "within_resolution"}


def _plan(rec, minimum_count=10) -> AnalysisPlan:
    return AnalysisPlan(
        protocol_id="alpha_welch_v0",
        roi_profile="posterior4",
        contrast=["eyes_closed", "eyes_open"],
        condition_map=rec.condition_map,
        minimum_count=minimum_count,
        apply_supplied_flags=True,
    )


def _reversed(plan):
    return plan.model_copy(update={"contrast": plan.contrast[::-1]})


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    """(case, plan) per recording with the plan in its drawn order; tests add the reversed order."""
    root = tmp_path_factory.mktemp("measured_contrast")
    rng = np.random.default_rng(1202)
    drawn = {f"rand{k:03d}": random_alpha_case(rng) for k in range(N_RANDOM)}
    drawn.update(boundary_alpha_cases())
    for name, db in (("level", 0.0), ("within_up", 0.08), ("within_down", -0.08), ("beyond_down", -0.12)):
        rec = build_alpha_recording({"C1": 5.0, "C2": 5.0 * 10 ** (db / 20)}, channels=ROI)
        drawn[name] = (rec, _plan(rec))
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0}, windows_per_condition=15, channels=ROI)
    drawn["short"] = (rec, _plan(rec, minimum_count=20))
    items = {
        name: (write_public_case(root, name, rec, "alpha_compare", "audit"), plan)
        for name, (rec, plan) in drawn.items()
    }
    return root, items


@pytest.fixture(params=get_args(spectral_tools.SpectralContractVersion))
def version(request, cases):
    root, items = cases
    _, _, _, output = episodes.measure_episode(root, *items["level"], request.param)
    missing = [field for field in CONTRAST_FIELDS if field not in output]
    if missing:
        pytest.skip(f"compute_spectrum reports no {', '.join(missing)} under contract {request.param}")
    return request.param


def _verifier(case, plan):
    return VerifierSpec(
        task_id=case.task_id,
        input_digest=case.input_digest,
        registry_version=case.registry_version,
        required_plan=plan,
    )


def _run(root, case, committed, required, version, forge=None):
    """Grade of one episode that commits `committed` and submits its verbatim tool output, optionally forged.

    Returns None when a tool or submit_result refuses the call.
    """
    try:
        episode, plan_id, qc, output = episodes.measure_episode(root, case, committed, version)
        submission = episodes.verbatim_submission(case.task_id, committed, plan_id, qc, output)
        episode.submit_result(forge(submission, plan_id, qc, output) if forge else submission)
    except ValueError:
        return None
    return episode.grade(_verifier(case, required))


def _both_orders(items):
    for name, (case, plan) in items.items():
        for ordered in (plan, _reversed(plan)):
            yield name, case, ordered


def test_tool_contrast_matches_reference_in_both_orders(cases, version):
    root, items = cases
    seen, checked = set(), 0
    for _, case, plan in _both_orders(items):
        ref = reference_result(case, load_signal(root, case), plan)
        if ref["status"] != "ok":
            continue
        output = episodes.measure_episode(root, case, plan, version)[3]
        assert output["contrast_unit"] == "dB", case.task_id
        assert output["contrast_value"] == pytest.approx(ref["contrast_value"], rel=RTOL, abs=1e-12), case.task_id
        assert output["direction"] == ref["direction"] == direction(output["contrast_value"]), case.task_id
        seen.add(output["direction"])
        checked += 1
    assert seen == DIRECTIONS
    assert checked >= 40


def test_reversing_the_committed_order_negates_contrast_and_mirrors_direction(cases, version):
    root, items = cases
    mirror = {
        "first_higher": "second_higher",
        "second_higher": "first_higher",
        "within_resolution": "within_resolution",
    }
    checked = 0
    for case, plan in items.values():
        forward = episodes.measure_episode(root, case, plan, version)[3]
        if forward is None or forward["abstention_reason"] is not None:
            continue
        backward = episodes.measure_episode(root, case, _reversed(plan), version)[3]
        assert backward["contrast_value"] == pytest.approx(-forward["contrast_value"], rel=RTOL, abs=1e-12)
        assert backward["direction"] == mirror[forward["direction"]], case.task_id
        assert backward["condition_values"] == forward["condition_values"], case.task_id
        checked += 1
    assert checked >= 20


def test_measured_abstention_reports_no_contrast(cases, version):
    root, items = cases
    seen = set()
    for _, case, plan in _both_orders(items):
        reason = reference_result(case, load_signal(root, case), plan)["reason"]
        if reason not in MEASURED_ABSTENTIONS:
            continue
        output = episodes.measure_episode(root, case, plan, version)[3]
        assert output["abstention_reason"] == reason, case.task_id
        assert output["condition_values"] is None, case.task_id
        assert all(output[field] is None for field in CONTRAST_FIELDS), case.task_id
        seen.add(reason)
    assert seen == MEASURED_ABSTENTIONS


def test_verbatim_tool_output_is_accepted_for_the_required_plan(cases, version):
    root, items = cases
    rewards = {
        (case.task_id, tuple(plan.contrast)): getattr(_run(root, case, plan, plan, version), "reward", None)
        for _, case, plan in _both_orders(items)
    }
    assert {key: reward for key, reward in rewards.items() if reward != 1} == {}


def test_wrong_plan_fails_even_with_internally_correct_contrast(cases, version):
    """A committed wrong plan yields self-consistent tool numbers, sometimes the required ones; it still earns 0."""
    root, items = cases
    false_accepts, same_numbers, tested = [], 0, 0
    for _, case, plan in _both_orders(items):
        required_output = episodes.measure_episode(root, case, plan, version)[3]
        qc_abstains = required_output is None
        for name, wrong in build_plan_mutations(case, plan).items():
            if qc_abstains and name not in QC_FIELDS_MUTATIONS:
                continue  # never committed, so the abstention from QC is still the right answer
            try:
                wrong_output = episodes.measure_episode(root, case, wrong, version)[3]
            except ValueError:
                continue  # commit_plan refused the plan, so the episode cannot reach a result
            if wrong_output is not None and wrong_output["abstention_reason"] is None:
                assert wrong_output["direction"] == direction(wrong_output["contrast_value"]), (case.task_id, name)
            grade = _run(root, case, wrong, plan, version)
            tested += 1
            if grade is not None and grade.reward:
                false_accepts.append((case.task_id, name))
            if (
                required_output is not None
                and required_output["abstention_reason"] is None
                and wrong_output is not None
                and all(wrong_output[k] == required_output[k] for k in ("condition_values", *CONTRAST_FIELDS))
            ):
                same_numbers += 1
                assert grade.reason == "incorrect_plan", (case.task_id, name)
    assert false_accepts == []
    assert tested >= 2 * len(items)
    assert same_numbers >= 10


def _straddling_pairs(target):
    """(first, second) powers whose 10·log10 ratio lies within BOUNDARY_REACH_DB of target, at several scales."""
    pairs = []
    for scale in BOUNDARY_SCALES:
        low = high = 10 ** (target / 10) * scale
        for _ in range(40):
            low, high = math.nextafter(low, 0.0), math.nextafter(high, math.inf)
            pairs += [(p, scale) for p in (low, high) if abs(10 * math.log10(p / scale) - target) <= BOUNDARY_REACH_DB]
    return pairs


@pytest.fixture
def injected_powers(monkeypatch):
    """Condition powers the tool and the replay grader both report, set per call; QC and evidence stay real."""
    powers = {}
    real_measure, real_replay = episode_module.measure_alpha, replay.replay_alpha

    def measure(*args, **kwargs):
        conditions, _, reason = real_measure(*args, **kwargs)
        return conditions, dict(powers), reason

    def replay_alpha(*args, **kwargs):
        evidence, _ = real_replay(*args, **kwargs)
        return evidence, dict(powers)

    monkeypatch.setattr(episode_module.SpectralEpisode, "_measure_signal", staticmethod(measure))
    monkeypatch.setattr(replay, "replay_alpha", replay_alpha)
    return powers


@pytest.mark.parametrize("target", [0.1, -0.1])
@pytest.mark.parametrize("reverse", [False, True], ids=["drawn_order", "reversed_order"])
def test_direction_agrees_one_step_either_side_of_the_resolution_band(
    cases, version, injected_powers, target, reverse
):
    """Injected powers one representable contrast either side of ±0.1 dB: tool, reference rule and grader agree."""
    root, items = cases
    case, plan = items["level"]
    plan = _reversed(plan) if reverse else plan
    powers = injected_powers

    def rounded(submission, plan_id, qc, output):
        shown = round(output["contrast_value"], 6)
        return submission.model_copy(update={"contrast_value": shown, "direction": direction(shown)})

    seen, disagreements = set(), []
    for first, second in _straddling_pairs(target):
        powers.clear()
        powers.update(zip(plan.contrast, (first, second), strict=True))
        expected = direction(10 * math.log10(first / second))
        output = episodes.measure_episode(root, case, plan, version)[3]
        verbatim = _run(root, case, plan, plan, version)
        from_rounded = _run(root, case, plan, plan, version, forge=rounded)
        observed = (output["direction"], direction(output["contrast_value"]), verbatim.reward)
        if observed != (expected, expected, 1):
            disagreements.append((first, second, expected, observed))
        if expected != "within_resolution" and from_rounded.reward:
            disagreements.append((first, second, "direction re-derived from the rounded contrast was accepted"))
        seen.add(expected)
    assert disagreements == []
    assert seen == {"within_resolution", "first_higher" if target > 0 else "second_higher"}


@pytest.mark.parametrize("target", [0.1, -0.1])
@pytest.mark.parametrize("reverse", [False, True], ids=["drawn_order", "reversed_order"])
def test_exactly_0p1_db_is_within_resolution(cases, version, injected_powers, monkeypatch, target, reverse):
    """With log10 pinned so the contrast is exactly ±0.1 dB, the tool and the grader both say within_resolution.

    Binary64 powers cannot reach the threshold, so math.log10 answers exactly 0.01 for one ratio; the test skips
    when the tool's contrast does not pass through math.log10.
    """
    root, items = cases
    case, plan = items["level"]
    plan = _reversed(plan) if reverse else plan
    ratio = 10**0.01
    real_log10 = math.log10
    pinned = {ratio: 0.01, 1.0 / ratio: -0.01}
    monkeypatch.setattr(math, "log10", lambda x: pinned.get(x, real_log10(x)))
    injected_powers.update(zip(plan.contrast, (ratio, 1.0) if target > 0 else (1.0, ratio), strict=True))
    output = episodes.measure_episode(root, case, plan, version)[3]
    if output["contrast_value"] != target:
        pytest.skip(f"compute_spectrum reported {output['contrast_value']!r}, not computed through math.log10")
    assert output["direction"] == "within_resolution"

    def claim(wrong):
        return lambda submission, plan_id, qc, output: submission.model_copy(update={"direction": wrong})

    rewards = {
        "verbatim": _run(root, case, plan, plan, version).reward,
        **{
            wrong: _run(root, case, plan, plan, version, forge=claim(wrong)).reward
            for wrong in ("first_higher", "second_higher")
        },
    }
    assert rewards == {"verbatim": 1, "first_higher": 0, "second_higher": 0}


def test_stale_and_forged_receipts_are_refused(cases, version):
    root, items = cases
    case, plan = items["near_resolution"]
    _, earlier_plan_id, _, earlier = episodes.measure_episode(root, case, plan, version)
    _, reversed_plan_id, _, reversed_output = episodes.measure_episode(root, case, _reversed(plan), version)
    forgeries = {
        "receipt_from_earlier_episode": lambda s, p, q, o: s.model_copy(update={"receipt_id": earlier["receipt_id"]}),
        "plan_id_from_earlier_episode": lambda s, p, q, o: s.model_copy(update={"plan_id": earlier_plan_id}),
        "earlier_episode_identity": lambda s, p, q, o: s.model_copy(
            update={"plan_id": earlier_plan_id, "receipt_id": earlier["receipt_id"]}
        ),
        "reversed_order_episode_output": lambda s, p, q, o: episodes.verbatim_submission(
            case.task_id, _reversed(plan), p, q, {**reversed_output, "receipt_id": o["receipt_id"]}
        ),
        "invented_receipt": lambda s, p, q, o: s.model_copy(update={"receipt_id": uuid4().hex}),
        "qc_receipt_after_commit": lambda s, p, q, o: s.model_copy(update={"receipt_id": q["qc_id"]}),
        "contrast_off_by_2e-3_dB": lambda s, p, q, o: s.model_copy(
            update={"contrast_value": o["contrast_value"] + 2e-3}
        ),
        "direction_from_other_order": lambda s, p, q, o: s.model_copy(
            update={"direction": reversed_output["direction"]}
        ),
    }
    assert {k: earlier[k] for k in CONTRAST_FIELDS} == {
        k: episodes.measure_episode(root, case, plan, version)[3][k] for k in CONTRAST_FIELDS
    }
    assert reversed_output["direction"] != earlier["direction"]
    rewards = {}
    for name, forge in forgeries.items():
        grade = _run(root, case, plan, plan, version, forge=forge)
        rewards[name] = 0 if grade is None else grade.reward
    assert rewards == dict.fromkeys(forgeries, 0)


def test_contrast_fields_added_to_evidence_are_replayed(cases, version):
    """Any field Evidence gains for the contrast must be recomputed by replay, so a forged value is caught."""
    added = set(Evidence.model_fields) - EVIDENCE_FIELDS_BEFORE_CONTRAST
    if not added:
        pytest.skip("Evidence carries no contrast fields; replay already recomputes the contrast from values")
    root, items = cases
    case, plan = items["within_up"]
    evidence, _ = replay.replay_alpha(root, case, plan, "p", "r")
    ref = reference_result(case, load_signal(root, case), plan)
    submission = Submission(
        task_id=case.task_id,
        plan_id="p",
        status="ok",
        condition_labels=list(plan.contrast),
        condition_values=ref["condition_values"],
        condition_unit="uV2",
        contrast_value=ref["contrast_value"],
        contrast_unit="dB",
        direction=ref["direction"],
        abstention_reason=None,
        receipt_id="r",
    )
    verifier = _verifier(case, plan)
    grade = replay.grade_submission(root, case, verifier, plan, submission, evidence, contract_version=version)
    assert grade.reward == 1
    forged = {}
    for field in sorted(added):
        value = getattr(evidence, field)
        if isinstance(value, float):
            forged[field] = evidence.model_copy(update={field: value + 1.0})
        elif value in DIRECTIONS:
            forged[field] = evidence.model_copy(update={field: next(iter(DIRECTIONS - {value}))})
    assert forged.keys() == added, f"extend this test to forge {sorted(added - forged.keys())}"
    rewards = {
        field: replay.grade_submission(root, case, verifier, plan, submission, bad, contract_version=version).reward
        for field, bad in forged.items()
    }
    assert rewards == dict.fromkeys(forged, 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
