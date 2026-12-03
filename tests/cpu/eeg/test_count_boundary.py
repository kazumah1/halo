"""Tests for opt-in training-only count-boundary mode."""

import json
import re
import unittest.mock as mock
from pathlib import Path

import numpy as np
import pytest

import projects.eeg.data.collection as coll
from projects.eeg.contracts.loading import load_public_case, load_signal
from projects.eeg.contracts.records import AnalysisPlan, VerifierSpec
from projects.eeg.data.collection import build_collection
from projects.eeg.data.demonstrations import run_teacher_episode, verify_trajectory
from projects.eeg.environment.episode import SpectralEpisode
from projects.eeg.generation import signals
from projects.eeg.generation.signals import SpectralRecipe
from projects.eeg.reference.adapter import reference_result
from tests.cpu.eeg._teacher_support import REQUEST_TEMPLATE, OracleMock, make_contract

BASE_CONFIG = {
    "family": "alpha_compare",
    "master_seed": 77120,
    "n_lineages": 6,
    "variant_weights": {"clean": 4, "supplied_flags": 2},
    "requests_per_lineage": 2,
    "split_seed": 7,
    "goal_families": {
        "train": ["direct", "lab_request"],
        "development": ["direct", "question"],
        "blind_test": ["shorthand"],
    },
    "twin_fraction": 0.0,
    "distractor_fraction": 0.0,
}
CB = {
    "lineages": 3,
    "seed": 9157031,
    "binding_accepted": [14, 17],
    "families": ["direct", "lab_request"],
    "max_search": 400,
}
MIN_CLAUSE = re.compile(r"(Require|Each condition needs at least) [^.]*\.")


def _cb_tasks(manifest):
    return [t for t in manifest["tasks"] if t["lineage_id"].startswith("cb-")]


@pytest.fixture(scope="module")
def cb_collection(tmp_path_factory):
    cfg = dict(BASE_CONFIG) | {"count_boundary": dict(CB)}
    out = tmp_path_factory.mktemp("cb") / "coll"
    return out, build_collection(cfg, out)


def test_opt_in_absent_is_identical(tmp_path):
    out_a, out_b = tmp_path / "a", tmp_path / "b"
    build_collection(dict(BASE_CONFIG), out_a)
    assignments = json.loads((out_a / "private" / "assignments.json").read_text())
    cfg_with_unused = dict(BASE_CONFIG)
    build_collection(cfg_with_unused, out_b, assignments)
    for sub in ("public", "trusted", "private"):
        fa = {p.relative_to(out_a): p.read_bytes() for p in (out_a / sub).rglob("*") if p.is_file()}
        fb = {p.relative_to(out_b): p.read_bytes() for p in (out_b / sub).rglob("*") if p.is_file()}
        assert fa == fb
    manifest = json.loads((out_a / "private" / "manifest.json").read_text())
    assert not _cb_tasks(manifest)
    assert all("split_reason" not in t for t in manifest["tasks"])


def test_count_boundary_validation(tmp_path):
    cfg = dict(BASE_CONFIG) | {"count_boundary": dict(CB) | {"families": ["question"]}}
    with pytest.raises(ValueError, match="subset"):
        build_collection(cfg, tmp_path / "badfam")
    cfg = dict(BASE_CONFIG) | {"count_boundary": dict(CB) | {"binding_accepted": [11]}}
    with pytest.raises(ValueError, match="12..19"):
        build_collection(cfg, tmp_path / "badval")
    erp = dict(BASE_CONFIG) | {"family": "erp_mean_contrast", "count_boundary": dict(CB)}
    with pytest.raises(ValueError, match="spectral-only"):
        build_collection(erp, tmp_path / "badfam2")


def test_cb_pair_structure_and_outcomes(cb_collection):
    out, manifest = cb_collection
    cbs = _cb_tasks(manifest)
    assert len(cbs) == 6
    assert {t["split"] for t in cbs} == {"train"}
    assert all(t["split_reason"] == "count_boundary" for t in cbs)
    assert all("split_reason" not in t for t in manifest["tasks"] if t not in cbs)
    by_lineage = {}
    for t in cbs:
        by_lineage.setdefault(t["lineage_id"], []).append(t)
    spec_targets = {
        lid: CB["binding_accepted"][i % len(CB["binding_accepted"])] for i, lid in enumerate(sorted(by_lineage))
    }
    assert spec_targets == {"cb-lin-0001": 14, "cb-lin-0002": 17, "cb-lin-0003": 14}
    for lid, tasks in by_lineage.items():
        assert len(tasks) == 2
        cases = [load_public_case(out / "public", t["task_id"]) for t in tasks]
        signal = load_signal(out / "public", cases[0])
        assert cases[0].input_digest == cases[1].input_digest
        assert {t["seed"] for t in tasks} == {tasks[0]["seed"]}
        verifiers = [
            VerifierSpec.model_validate_json((out / "trusted" / "verifier" / f"{t['task_id']}.json").read_text())
            for t in tasks
        ]
        plans = [v.required_plan for v in verifiers]
        assert plans[0].model_copy(update={"minimum_count": plans[1].minimum_count}) == plans[1]
        minima = sorted(p.minimum_count for p in plans)
        assert minima == [10, 20]
        stripped = {MIN_CLAUSE.sub("<MIN>", c.goal) for c in cases}
        assert len(stripped) == 1, [c.goal for c in cases]
        assert all("seconds" in c.goal or "clean data" in c.goal for c in cases)
        assert "windows" not in cases[0].goal
        for case, plan, task in zip(cases, plans, tasks, strict=True):
            res = reference_result(case, signal, plan)
            expected = "answerable" if plan.minimum_count == 10 else "insufficient_clean_windows"
            got = "answerable" if res["status"] == "ok" else res["reason"]
            assert got == expected == task["intended_outcome"]
            if plan.minimum_count == 10:
                counts = res["conditions"]
                binding = task["binding_condition"]
                assert counts[binding]["n_accepted"] == spec_targets[lid]
                for label, cond in counts.items():
                    assert cond["retention"] >= 0.5
        prov = json.loads((out / "private" / "provenance" / f"{tasks[0]['task_id']}.json").read_text())
        assert prov["split_reason"] == "count_boundary"


def test_cb_episode_tools_agree(cb_collection):
    out, manifest = cb_collection
    for t in _cb_tasks(manifest):
        case = load_public_case(out / "public", t["task_id"])
        plan = VerifierSpec.model_validate_json(
            (out / "trusted" / "verifier" / f"{t['task_id']}.json").read_text()
        ).required_plan
        ep = SpectralEpisode(out / "public", case, contract_version="v1")
        qc = ep.summarize_qc(case.recording_handle, plan.roi_profile, plan.apply_supplied_flags)
        assert qc["abstention_reason"] is None
        plan_id = ep.commit_plan(case.recording_handle, qc["qc_id"], plan)["plan_id"]
        result = ep.compute_spectrum(plan_id)
        expected = None if plan.minimum_count == 10 else "insufficient_clean_windows"
        assert result["abstention_reason"] == expected


def test_cb_separation(cb_collection):
    out, manifest = cb_collection
    spec = json.loads(
        (Path(__file__).resolve().parents[3] / "projects" / "eeg" / "fixtures" / "minimum_pairs.json").read_text()
    )
    sup_seeds = {e["seed"] for e in spec["lineages"]}
    sup_ids = {t["task_id"] for e in spec["lineages"] for t in e["tasks"].values()}
    default_ids = {t["task_id"] for t in manifest["tasks"] if not t["lineage_id"].startswith("cb-")}
    default_seeds = {t["seed"] for t in manifest["tasks"] if not t["lineage_id"].startswith("cb-")}
    sup_goals = set()
    for e in spec["lineages"]:
        for role, task in e["tasks"].items():
            sup_goals.add(task["task_id"])
    for t in _cb_tasks(manifest):
        assert t["task_id"] not in sup_ids and t["task_id"] not in default_ids
        assert t["seed"] not in sup_seeds and t["seed"] not in default_seeds
        case = load_public_case(out / "public", t["task_id"])
        goal = case.goal
        # no held-out markers (same token/phrase list as the train marker test)
        tokens = [x for x in re.split(r"[^A-Za-z0-9']+", goal.lower()) if x]
        for marker in ("over", "minus", "exceed", "pair", "quartet", "four", "two", "window", "windows"):
            assert marker not in tokens, goal
        for ch in ("o1", "o2", "p3", "p4"):
            assert ch not in tokens, goal
        for phrase in ("compare with", "closed-eyes rest", "open-eyes rest", "mark as bad", "marks as unreliable"):
            assert phrase not in goal.lower(), goal
        assert "?" not in goal


def test_planted_overlap_detected():
    # reusing a supplemental seed is refused during cb generation
    spec = json.loads(
        (Path(__file__).resolve().parents[3] / "projects" / "eeg" / "fixtures" / "minimum_pairs.json").read_text()
    )
    sup_seed = spec["lineages"][0]["seed"]
    cfg = dict(BASE_CONFIG) | {"count_boundary": dict(CB) | {"lineages": 1}}
    found = {
        "seed": sup_seed,
        "recipe": signals.sample_recipe(np.random.default_rng(0), "clean"),
        "plan": AnalysisPlan(
            protocol_id="alpha_welch_v0",
            roi_profile="posterior4",
            contrast=["eyes_closed", "eyes_open"],
            condition_map={"C1": "eyes_closed", "C2": "eyes_open"},
            minimum_count=10,
            apply_supplied_flags=True,
        ),
        "counts": {},
        "binding": "eyes_open",
        "attempts": 1,
    }
    with mock.patch.object(coll, "_cb_search", return_value=found):
        with pytest.raises(RuntimeError, match="collides"):
            coll._build_count_boundary(
                coll._validate_count_boundary(dict(CB) | {"lineages": 1}, cfg, coll._FAMILIES["alpha_compare"]),
                cfg,
                coll._FAMILIES["alpha_compare"],
                Path("/tmp/nonexistent-cb-dir"),
                {},
                [],
                set(),
            )


def test_pair_phrasing_spec_validation():
    base = signals.sample_recipe(np.random.default_rng(0), "clean").to_parameters()
    SpectralRecipe.from_parameters(base)  # absent key still validates
    SpectralRecipe.from_parameters(base | {"pair_phrasing": 1.0})
    with pytest.raises(ValueError, match="extra"):
        SpectralRecipe.from_parameters(base | {"unknown_key": 1.0})
    with pytest.raises(ValueError, match="pair_phrasing"):
        SpectralRecipe.from_parameters(base | {"pair_phrasing": 2.0})


def test_cb_mock_teacher_coverage(cb_collection, tmp_path):
    out, manifest = cb_collection
    contract = make_contract()
    lineage_tasks = _cb_tasks(manifest)[:2]
    grades = {}
    for t in lineage_tasks:
        case = load_public_case(out / "public", t["task_id"])
        verifier = VerifierSpec.model_validate_json(
            (out / "trusted" / "verifier" / f"{t['task_id']}.json").read_text()
        )
        oracle = OracleMock(out)
        traj = run_teacher_episode(out / "public", case, contract, oracle, dict(REQUEST_TEMPLATE), 0)
        path = tmp_path / f"{t['task_id']}.json"
        path.write_text(json.dumps(traj, indent=2) + "\n")
        grade = verify_trajectory(case, verifier, path, out / "public", contract)
        grades[verifier.required_plan.minimum_count] = grade
        assert grade.success, (t["task_id"], grade.reason)
    assert sorted(grades) == [10, 20]
    # a mock that commits the wrong minimum on the min-20 task must fail grading
    t20 = next(t for t in lineage_tasks if t["intended_outcome"] == "insufficient_clean_windows")
    case = load_public_case(out / "public", t20["task_id"])
    verifier = VerifierSpec.model_validate_json((out / "trusted" / "verifier" / f"{t20['task_id']}.json").read_text())
    wrong = OracleMock(out, plan_overrides={"minimum_count": 10})
    traj = run_teacher_episode(out / "public", case, contract, wrong, dict(REQUEST_TEMPLATE), 0)
    path = tmp_path / "wrong.json"
    path.write_text(json.dumps(traj, indent=2) + "\n")
    grade = verify_trajectory(case, verifier, path, out / "public", contract)
    assert not grade.success


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
