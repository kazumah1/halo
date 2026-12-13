"""Pair-level transfer scoring: pair relations against the reference, decisions apart from submission, and
lineage-clustered intervals."""

import json
import math
from dataclasses import replace

import pytest

from projects.eeg.contracts.records import AnalysisPlan, VerifierSpec
from projects.eeg.evaluation.analytic import build_alpha_recording
from projects.eeg.evaluation.cases import write_public_case
from projects.eeg.evaluation.pair_transfer import (
    audit_pairs,
    compare,
    decision_record,
    lineage_difference,
    load_cohort,
    pair_outcomes,
)

from ._trajectory_support import Episode, required_plan

ROI = ("O1", "O2", "P3", "P4")
META = {
    "type": "meta",
    "system_prompt": "prompt",
    "rollout": {"backend": "vllm", "temperature": 0.2, "max_tokens": 1024, "model_name": "eeg-base"},
    "tools": ["inspect_recording", "summarize_qc", "commit_plan", "compute_spectrum", "submit_result"],
    "split": "development",
    "max_turns": 10,
}


def _plan(rec, minimum=10, contrast=("eyes_closed", "eyes_open")):
    return AnalysisPlan(
        protocol_id="alpha_welch_v0",
        roi_profile="posterior4",
        contrast=list(contrast),
        condition_map=dict(rec.condition_map),
        minimum_count=minimum,
        apply_supplied_flags=True,
    )


def _write_cohort(tmp_path, specs):
    """specs: (lineage, pair_type, [(task_id, recording, plan), (task_id, recording, plan)])."""
    rows, pairs = [], []
    for lineage, pair_type, members in specs:
        for task_id, rec, plan in members:
            case = write_public_case(tmp_path, task_id, rec, "alpha_compare", "Compare alpha.")
            spec = VerifierSpec(
                task_id=task_id, input_digest=case.input_digest, registry_version="eeg_v0", required_plan=plan
            )
            rows.append(json.dumps({"task_id": task_id, "verifier_spec": spec.model_dump_json()}))
        pairs.append({"lineage": lineage, "pair_type": pair_type, "tasks": [m[0] for m in members]})
    return load_cohort(tmp_path, ("\n".join(rows) + "\n").encode(), {"pairs": pairs})


def _valid_specs():
    relabel = build_alpha_recording({"C1": 5.0, "C2": 10.0}, channels=ROI)
    twin = replace(
        relabel,
        spans=tuple((a, b, {"C1": "K7", "C2": "K9"}[c]) for a, b, c in relabel.spans),
        condition_map={"K7": "eyes_open", "K9": "eyes_closed"},
    )
    reversal = build_alpha_recording({"C1": 4.0, "C2": 9.0}, channels=ROI)
    boundary = build_alpha_recording({"C1": 6.0, "C2": 11.0}, windows_per_condition=15, channels=ROI)
    return [
        ("L-inv", "invariant", [("inv-a", relabel, _plan(relabel)), ("inv-b", twin, _plan(twin))]),
        (
            "L-rev",
            "reversed",
            [
                ("rev-a", reversal, _plan(reversal)),
                ("rev-b", reversal, _plan(reversal, contrast=("eyes_open", "eyes_closed"))),
            ],
        ),
        ("L-cnt", "count_threshold", [("cnt-a", boundary, _plan(boundary)), ("cnt-b", boundary, _plan(boundary, 20))]),
    ]


def test_valid_pairs_pass_the_reference_audit(tmp_path):
    audit = audit_pairs(_write_cohort(tmp_path, _valid_specs()))
    assert audit["valid"], audit
    assert audit["pair_types"] == {"count_threshold": 1, "invariant": 1, "reversed": 1}
    assert audit["smallest_reversed_contrast_db"] == pytest.approx(20 * math.log10(9 / 4))


def test_broken_pairs_are_named(tmp_path):
    near = build_alpha_recording({"C1": 5.0, "C2": 5.2}, channels=ROI)
    roomy = build_alpha_recording({"C1": 6.0, "C2": 11.0}, windows_per_condition=25, channels=ROI)
    # Bad spans reject 16 of 30 eyes-open windows: 14 accepted fails 50% retention at either minimum.
    lossy = build_alpha_recording({"C1": 3.0, "C2": 8.0}, windows_per_condition=30, channels=ROI)
    lossy = replace(lossy, bad_spans=((0, 16 * 500),))
    specs = [
        (
            "L-near",
            "reversed",
            [("n-a", near, _plan(near)), ("n-b", near, _plan(near, contrast=("eyes_open", "eyes_closed")))],
        ),
        ("L-roomy", "count_threshold", [("r-a", roomy, _plan(roomy)), ("r-b", roomy, _plan(roomy, 20))]),
        ("L-lossy", "count_threshold", [("l-a", lossy, _plan(lossy)), ("l-b", lossy, _plan(lossy, 20))]),
        ("L-copy", "invariant", [("c-a", near, _plan(near)), ("c-b", near, _plan(near, 20))]),
    ]
    audit = audit_pairs(_write_cohort(tmp_path, specs))
    assert not audit["valid"]
    assert audit["pair_findings"]["L-near"] == ["contrast is within 1.0 dB of zero"]
    assert audit["pair_findings"]["L-roomy"] == ["the higher minimum does not give a clean-window abstention"]
    assert audit["pair_findings"]["L-lossy"] == [
        "the lower minimum does not give an answer",
        "retention below 50% contributes to the abstention",
    ]
    assert audit["pair_findings"]["L-copy"][0] == "plans differ beyond the condition codes"
    assert audit["recordings_shared_across_lineages"] == [["L-copy", "L-near"]]


ANSWER = {
    "receipt_id": "r-1",
    "condition_values": {"eyes_closed": 8.0, "eyes_open": 2.0},
    "condition_unit": "uV2",
    "abstention_reason": None,
    "contrast_value": 6.020599913279624,
    "contrast_unit": "dB",
    "direction": "first_higher",
}


def _task(lineage="L1", pair_type="invariant", minimum=10, expected=None):
    return {
        "lineage": lineage,
        "pair_type": pair_type,
        "plan": required_plan(minimum),
        "recording": lineage,
        "expected": expected,
        "direction": None if expected else ANSWER["direction"],
        "contrast": None if expected else ANSWER["contrast_value"],
        "condition_values": None if expected else ANSWER["condition_values"],
    }


def _episode(task_id, *, seconds=20, output=ANSWER, measure=True, nudge_first=False, submit=None, solved=False):
    episode = Episode("Compare alpha with 20 clean seconds.", version="v4", task_id=task_id)
    if nudge_first:
        episode.text("Done.").nudge()
    episode.commit_literal(required_plan(10), seconds, "seconds")
    if measure:
        episode.call("compute_spectrum", {"plan_id": "p-1"}, output)
    if submit is not None:
        episode.call("submit_result", {"submission": {"task_id": task_id, **submit}}, {"accepted": True})
    row = episode.row(solved)
    row["info"] |= {"eeg_contract_version": "v4", "eeg_submission_nudged": nudge_first}
    return row


def test_a_correct_decision_counts_without_a_submission_or_a_passing_grade():
    record = decision_record(_episode("t"), _task())
    assert record["correct_plan_committed"] and record["correct_decision_reached"]
    assert record["correct_decision_before_recovery"]
    assert not record["submission_recorded"] and not record["success"]


def test_a_wrong_minimum_or_a_measurement_off_the_reference_is_not_a_decision():
    wrong_minimum = decision_record(_episode("t", seconds=40), _task())
    assert not wrong_minimum["correct_plan_committed"] and not wrong_minimum["correct_decision_reached"]
    flipped = ANSWER | {"contrast_value": -ANSWER["contrast_value"], "direction": "second_higher"}
    off = decision_record(_episode("t", output=flipped), _task())
    assert off["correct_plan_committed"] and not off["correct_decision_reached"]


def test_a_decision_made_after_the_submission_reminder_is_not_before_recovery():
    record = decision_record(_episode("t", nudge_first=True), _task())
    assert record["correct_decision_reached"] and not record["correct_decision_before_recovery"]


def test_abstentions_are_supported_only_by_the_reference_reason():
    abstain = {"status": "abstain", "abstention_reason": "insufficient_clean_windows", "receipt_id": "r-1"}
    false = decision_record(_episode("t", submit=abstain), _task())
    assert false["unsupported_abstention"] and false["false_abstention"]
    measured = {
        **ANSWER,
        "condition_values": None,
        "contrast_value": None,
        "direction": None,
        "abstention_reason": "insufficient_clean_windows",
    }
    task = _task(minimum=10, expected="insufficient_clean_windows")
    backed = decision_record(_episode("t", output=measured, submit=abstain), task)
    assert backed["correct_decision_reached"] and not backed["unsupported_abstention"]
    invented = abstain | {"receipt_id": "never-issued"}
    assert decision_record(_episode("t", output=measured, submit=invented), task)["unsupported_abstention"]
    wrong_reason = abstain | {"abstention_reason": "unresolvable_band_power"}
    assert decision_record(_episode("t", output=measured, submit=wrong_reason), task)["unsupported_abstention"]


def test_a_wrong_signed_recorded_answer_is_counted():
    submitted = {"status": "ok", "direction": "second_higher", "receipt_id": "r-1"}
    assert decision_record(_episode("t", submit=submitted), _task())["wrong_direction_submitted"]


def test_a_budget_cut_episode_counts_as_truncated():
    row = _episode("t")
    row["info"]["output_budget_exhausted"] = True
    assert decision_record(row, _task())["truncated"]


def test_an_episode_with_a_generation_error_is_an_infrastructure_loss():
    row = _episode("t") | {"generation_error": "timeout"}
    assert decision_record(row, _task()) == {"infrastructure_loss": True}


def test_a_pair_needs_both_members():
    cohort = {"a": _task("L1"), "b": _task("L1")}
    rep = {
        "a": decision_record(_episode("a"), cohort["a"]),
        "b": decision_record(_episode("b", seconds=40), cohort["b"]),
    }
    outcome = pair_outcomes(rep, cohort)["L1"]
    assert not outcome["correct_decision_reached"] and not outcome["correct_plan_committed"]


def test_stratified_lineage_bootstrap_keeps_pair_types_and_is_seeded():
    # Within each pair type every lineage moves alike, so resampling inside types cannot change the mean.
    differences = {f"i{k}": 1.0 for k in range(4)} | {f"r{k}": 0.0 for k in range(4)}
    strata = {lineage: lineage[0] for lineage in differences}
    result = lineage_difference(differences, strata, seed=3, draws=2000)
    assert result["mean_difference"] == 0.5
    assert result["lineage_bootstrap_interval"] == [0.5, 0.5]
    assert (result["lineages_gained"], result["lineages_lost"]) == (4, 0)
    varied = {f"x{k}": float(k % 3 - 1) for k in range(12)}
    one = lineage_difference(varied, dict.fromkeys(varied, "x"), seed=5, draws=500)
    assert one == lineage_difference(varied, dict.fromkeys(varied, "x"), seed=5, draws=500)
    assert one["lineage_bootstrap_interval"][0] < 0 < one["lineage_bootstrap_interval"][1]


def _cohort(lineages=6):
    types = ("invariant", "reversed", "count_threshold")
    return {f"L{k}-{m}": _task(f"L{k}", types[k % 3]) for k in range(lineages) for m in ("a", "b")}


def _archive(rows, meta=META):
    return ("\n".join(json.dumps(row) for row in [meta, *rows]) + "\n").encode()


def test_a_completion_only_gain_is_not_read_as_a_decision_gain():
    cohort = _cohort()
    submit = {"status": "ok", "direction": "first_higher", "receipt_id": "r-1"}
    base = _archive([_episode(t) for t in cohort])
    trained = _archive([_episode(t, submit=submit, solved=True) for t in cohort])
    report = compare({"base": [base], "lora": [trained]}, cohort, draws=500)
    comparison = report["comparisons"]["lora"]
    assert comparison["status"] == "complete"
    assert comparison["success"]["mean_difference"] == 1.0
    assert comparison["correct_decision_reached"]["mean_difference"] == 0.0
    assert comparison["interpretation"] == "pair_success_gain_without_decision_gain"
    assert report["arms"]["base"]["episodes"]["correct_decision_reached"] == 12
    assert report["arms"]["base"]["episodes"]["submission_recorded"] == 0


def test_repetitions_are_averaged_within_a_lineage_before_pairing():
    cohort = _cohort(3)
    solved = [_episode(t, solved=True) for t in cohort]
    unsolved = [_episode(t) for t in cohort]
    report = compare(
        {"base": [_archive(unsolved), _archive(unsolved)], "lora": [_archive(solved), _archive(unsolved)]},
        cohort,
        draws=200,
    )
    assert report["comparisons"]["lora"]["success"]["mean_difference"] == 0.5
    assert [rep["success"] for rep in report["arms"]["lora"]["pairs"]] == [3, 0]


def test_infrastructure_losses_block_the_paired_comparison():
    cohort = _cohort(3)
    rows = [_episode(t) for t in cohort]
    rows[0] = rows[0] | {"generation_error": "server closed"}
    report = compare({"base": [_archive([_episode(t) for t in cohort])], "lora": [_archive(rows)]}, cohort, draws=100)
    assert report["comparisons"]["lora"] == {"baseline": "base", "status": "infrastructure_losses"}
    assert report["arms"]["lora"]["episodes"]["infrastructure_losses"] == 1
    assert report["arms"]["lora"]["pairs"][0]["infrastructure_losses"] == 1


def test_a_checklist_prompt_may_differ_but_rollout_settings_may_not():
    cohort = _cohort(3)
    rows = [_episode(t) for t in cohort]
    report = compare(
        {"base": [_archive(rows)], "checklist": [_archive(rows, META | {"system_prompt": "checklist"})]},
        cohort,
        draws=100,
    )
    assert report["arms"]["base"]["system_prompt_sha256"] != report["arms"]["checklist"]["system_prompt_sha256"]
    hotter = META | {"rollout": META["rollout"] | {"temperature": 0.7}}
    with pytest.raises(ValueError, match="different rollout"):
        compare({"base": [_archive(rows)], "lora": [_archive(rows, hotter)]}, cohort, draws=100)
    capped = META | {"env_kwargs": {"max_tool_calls": 16}}
    with pytest.raises(ValueError, match="different rollout"):
        compare({"base": [_archive(rows)], "lora": [_archive(rows, capped)]}, cohort, draws=100)


def test_a_repetition_must_cover_every_scheduled_task_once():
    cohort = _cohort(3)
    rows = [_episode(t) for t in cohort]
    with pytest.raises(ValueError, match="one episode for every scheduled task"):
        compare({"base": [_archive(rows[:-1])]}, cohort)
    with pytest.raises(ValueError, match="one episode for every scheduled task"):
        compare({"base": [_archive(rows + rows[:1])]}, cohort)


def test_arms_pair_repetitions_by_sampling_seed():
    cohort = _cohort(3)
    rows = [_episode(t) for t in cohort]

    def seeded(seed):
        return _archive(rows, META | {"eeg_sampling_seed": seed})

    report = compare({"base": [seeded(1042), seeded(1043)], "lora": [seeded(1043), seeded(1042)]}, cohort, draws=100)
    assert report["arms"]["lora"]["sampling_seeds"] == [1042, 1043]
    with pytest.raises(ValueError, match="sampling seeds"):
        compare({"base": [seeded(1042)], "lora": [seeded(1043)]}, cohort, draws=100)
    with pytest.raises(ValueError, match="repeats a sampling seed"):
        compare({"base": [seeded(1042), seeded(1042)]}, cohort, draws=100)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
