"""Failure and aggregation checks for the fixed-adapter development run."""

import json
from hashlib import sha256

import pytest

from projects.eeg.contracts.spectral_tools import SYSTEM_PROMPTS
from projects.eeg.evaluation.checklist import CHECKLIST_META_KEY, checklist_provenance, locked_checklist_prompt
from projects.eeg.halo import fixed_adapter, fixed_report, replay_fixed


def test_only_checklist_metadata_and_seed_may_change():
    standard = {"env_kwargs": {}, "system_prompt": SYSTEM_PROMPTS["v4"], "eeg_sampling_seed": 1042}
    checklist = standard | {
        "system_prompt": locked_checklist_prompt("v4"),
        CHECKLIST_META_KEY: checklist_provenance(),
        "env_kwargs": {"checklist_control": True},
    }
    expected = fixed_report.settings(standard, "base", 1042)
    assert fixed_report.settings(checklist, "checklist", 1042) == expected
    assert fixed_report.settings(checklist, "trained_checklist", 1042) == expected
    with pytest.raises(ValueError, match="prompt"):
        fixed_report.settings(standard, "trained_checklist", 1042)
    assert fixed_report.settings(standard | {"temperature": 1}, "trained", 1042) != expected
    for meta in (standard | {"eeg_sampling_seed": 1043}, checklist, standard | {CHECKLIST_META_KEY: {}}):
        with pytest.raises(ValueError):
            fixed_report.settings(meta, "base", 1042)


def test_client_must_solve_both_requests_in_the_same_repetition(tmp_path, monkeypatch):
    def archive(successful):
        rows = [{"type": "meta"}] + [{"type": "episode", "id": i, "ok": i in successful} for i in ("a", "b")]
        return "\n".join(map(json.dumps, rows)).encode()

    tasks = dict.fromkeys(("a", "b"), {"lineage": "r", "pair_type": "invariant"})
    arms = {"trained": [archive("ab")] * 3, "base": [archive("a"), archive("b"), archive("ab")]}
    arms["checklist"] = arms["base"]
    monkeypatch.setattr(
        fixed_report, "score", lambda public, item, row: dict.fromkeys(fixed_report.POLICIES, row["ok"])
    )
    summary = fixed_report.client_scores(tmp_path, tasks, tasks, arms)
    assert summary["counts"]["base"]["episodes"]["native"] == 4
    assert summary["counts"]["base"]["pairs"]["native"] == 1
    assert summary["native_trained_minus_client_pairs"]["base"]["native"]["mean_difference"] == pytest.approx(2 / 3)
    arms["trained_checklist"] = [archive("ab")] * 3
    crossed = fixed_report.client_scores(tmp_path, tasks, tasks, arms)
    trials = crossed["pair_trials"]
    assert [r["seed"] for r in trials] == list(fixed_adapter.SEEDS)
    assert [r["solved"]["base"] for r in trials] == [[], [], list(fixed_report.POLICIES)]
    assert all(r["recording"] == 1 and r["relation"] == "invariant" for r in trials)
    delta = crossed["native_trained_checklist_minus_client_pairs"]
    assert delta["checklist"]["verbatim_direct"]["mean_difference"] == pytest.approx(2 / 3)
    assert delta["trained"]["native"]["mean_difference"] == 0
    matched = crossed["matched_client_trained_minus_base"]
    assert matched["checklist"]["native"] == delta["checklist"]["native"]
    # Give both arms perfect JSON recovery. Keep the native and asymmetric contrasts distinct.
    arms["trained_checklist"] = arms["base"]
    monkeypatch.setattr(
        fixed_report,
        "score",
        lambda public, item, row: dict.fromkeys(fixed_report.POLICIES, row["ok"]) | {"verbatim_direct": True},
    )
    repaired = fixed_report.client_scores(tmp_path, tasks, tasks, arms)
    controls = repaired["matched_client_trained_minus_base"]
    assert controls["ordinary"]["verbatim_direct"]["mean_difference"] == 0
    assert controls["ordinary"]["native"]["mean_difference"] == pytest.approx(2 / 3)
    assert repaired["native_trained_checklist_minus_client_pairs"]["checklist"]["verbatim_direct"][
        "mean_difference"
    ] == pytest.approx(-2 / 3)
    arms["trained"][0] = arms["trained"][0].replace(b'"a"', b'"b"')
    with pytest.raises(ValueError, match="Incomplete"):
        fixed_report.client_scores(tmp_path, tasks, tasks, arms)


def test_generated_dataset_and_pair_membership_are_both_pinned(tmp_path):
    dataset, pairs = tmp_path / "frozen/development.jsonl", tmp_path / "data/trusted/pairs.json"
    for path in (dataset, pairs):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"ok")
    digest = sha256(b"ok").hexdigest()
    expected = {"identity": {"dataset_sha256": digest}, "pairs_sha256": digest}
    replay_fixed.check_inputs(tmp_path, expected)
    for path in (pairs, dataset):
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="Regenerated"):
            replay_fixed.check_inputs(tmp_path, expected)
        path.write_bytes(b"ok")


def test_fresh_mode_never_silently_disables_the_original_lock(tmp_path):
    with pytest.raises(ValueError, match="Omit"):
        replay_fixed.run(tmp_path, tmp_path, True, replay_fixed.ORIGINAL_SEED)


def test_fresh_mode_counts_normalized_matches_without_exposing_goals(tmp_path, monkeypatch):
    monkeypatch.setattr(replay_fixed, "EVIDENCE", tmp_path)
    keys = ("task_id", "lineage_id", "seed", "input_digest", "signal_fingerprint", "normalized_goal")
    raw = json.dumps(dict.fromkeys(keys, [sha256(b"same goal").hexdigest()])).encode()
    (tmp_path / "export-hashes.json").write_bytes(raw)
    monkeypatch.setattr(replay_fixed, "EXPORT_SHA256", sha256(raw).hexdigest())
    (tmp_path / "frozen").mkdir()
    (tmp_path / "frozen/development.jsonl").write_text(json.dumps({"task_id": "a", "prompt": "SAME   goal"}))
    directory = tmp_path / "data/private/provenance"
    directory.mkdir(parents=True)
    (directory / "a.json").write_text(
        json.dumps({"case_spec": {"lineage_id": "b", "seed": 1}, "input_digest": "x", "signal_fingerprint": "y"})
    )
    assert replay_fixed.check_overlap(tmp_path) == dict.fromkeys(keys, 0) | {"normalized_goal": 1}


def test_four_arm_comparison_requires_new_recordings(tmp_path):
    assert fixed_adapter.study_arms(False) == ("base", "trained", "checklist")
    assert fixed_adapter.study_arms(True) == (*fixed_adapter.ARMS, "trained_checklist")
    with pytest.raises(ValueError, match="fresh seed"):
        replay_fixed.run(tmp_path, tmp_path, True, cross_prompts=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
