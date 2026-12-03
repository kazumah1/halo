"""Tests for the development-only minimum-pairs diagnostic set."""

import json
from pathlib import Path

import pytest

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.data import minimum_pairs as mp
from projects.eeg.generation.signals import GOAL_FAMILIES

SPEC_PATH = Path(__file__).resolve().parents[3] / "projects" / "eeg" / "fixtures" / "minimum_pairs.json"
CONFIG_DIR = Path(__file__).resolve().parents[3] / "projects" / "eeg" / "data" / "configs"
TWO = ["minpair-lin-03", "minpair-lin-06"]  # one edge control, one boundary


@pytest.fixture(scope="module")
def spec():
    return mp.load_spec(SPEC_PATH)


@pytest.fixture(scope="module")
def built(tmp_path_factory, spec):
    out = tmp_path_factory.mktemp("minpairs") / "coll"
    mp.build(spec, out, TWO)
    return out


def test_goal_families_prefix_unchanged(spec):
    assert GOAL_FAMILIES[:7] == (
        "direct",
        "question",
        "channel_explicit",
        "lab_request",
        "ratio_wording",
        "shorthand",
        "narrative",
    )
    assert GOAL_FAMILIES[-2:] == ("minimum_seconds", "minimum_windows")


def test_new_families_absent_from_configs(spec):
    for path in CONFIG_DIR.glob("*.json"):
        families = json.loads(path.read_text())["goal_families"]
        for names in families.values():
            assert not set(names) & {"minimum_seconds", "minimum_windows"}, path


def test_select_reproduces_spec_lineages(tmp_path, spec):
    clone = tmp_path / "spec.json"
    clone.write_text(SPEC_PATH.read_text())
    before = {e["lineage_id"]: e for e in mp.load_spec(clone)["lineages"]}
    mp.select(clone, TWO)
    after = mp.load_spec(clone)
    assert after["task_ids"] == spec["task_ids"]
    for lid in TWO:
        assert after["lineages"][[e["lineage_id"] for e in after["lineages"]].index(lid)] == before[lid]


def test_build_layout_and_shared_recording(built):
    for sub in ("public", "trusted/verifier", "private/provenance", "trusted/splits"):
        assert (built / sub).exists()
    tasks = json.loads((built / "private" / "manifest.json").read_text())["tasks"]
    assert len(tasks) == 8
    assert {t["split"] for t in tasks} == {"development"}
    by_lineage = {}
    for t in tasks:
        by_lineage.setdefault(t["lineage_id"], set()).add(t["input_digest"])
    assert all(len(d) == 1 for d in by_lineage.values())
    dev = json.loads((built / "trusted" / "splits" / "development.json").read_text())
    assert sorted(dev) == sorted(t["task_id"] for t in tasks)
    assert json.loads((built / "trusted" / "splits" / "train.json").read_text()) == []


def test_goals_differ_only_in_min_clause(built, spec):
    for entry in spec["lineages"]:
        if entry["lineage_id"] not in TWO:
            continue
        stripped = set()
        goals = {}
        for role, task in entry["tasks"].items():
            goal = load_public_case(built / "public", task["task_id"]).goal
            goals[role] = goal
            stripped.add(mp._strip_min_clause(goal))
        assert len(stripped) == 1, goals
        assert goals["s20"] != goals["w10"]
        assert goals["s20"] != goals["s40"]
        # seconds clause renders the equivalent duration; windows clause the count
        assert "Require 20 clean seconds per condition." in goals["s20"]
        assert "Require 10 clean windows per condition." in goals["w10"]
        assert "Require 40 clean seconds per condition." in goals["s40"]
        assert "Require 20 clean windows per condition." in goals["w20"]


def test_pair_manifest(built):
    pairs = json.loads((built / "trusted" / "minimum_pairs.json").read_text())["pairs"]
    assert len(pairs) == 8
    kinds = {(p["pair_id"].split(":")[1], p["relation"]) for p in pairs}
    assert ("equiv_min10", "same_plan_same_outcome") in kinds
    assert ("step_seconds", "minimum_only_outcome_changes") in {
        (p["pair_id"].split(":")[1], p["relation"]) for p in pairs if p["pair_id"].startswith("minpair-lin-06")
    }


def test_check_passes(tmp_path, spec):
    failures = mp.check(spec, tmp_path / "chk", [], TWO)
    assert failures == []
    report = json.loads((tmp_path / "chk" / "check.json").read_text())
    assert report["results"]["byte_identical"]
    assert report["results"]["audit_findings"] == []


def test_check_fails_on_planted_violation(tmp_path, spec):
    bad = json.loads(json.dumps(spec))
    for entry in bad["lineages"]:
        if entry["lineage_id"] == "minpair-lin-03":
            entry["tasks"]["w10"]["required_plan"]["apply_supplied_flags"] = not entry["tasks"]["w10"][
                "required_plan"
            ]["apply_supplied_flags"]
    failures = mp.check(bad, tmp_path / "bad", [], ["minpair-lin-03"])
    assert failures


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
