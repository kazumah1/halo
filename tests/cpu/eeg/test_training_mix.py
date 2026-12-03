"""Tests for the training-mix builder: selection, coverage, isolation, verify."""

import json

import pytest

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import VerifierSpec
from projects.eeg.data import training_mix
from projects.eeg.data.collection import build_collection
from projects.eeg.data.demonstrations import export_sft_rows, run_teacher_episode, verify_trajectory
from projects.eeg.data.training_mix import build_mix, parse_minimum_literal, verify_mix
from tests.cpu.eeg import _teacher_support as ts


@pytest.fixture(scope="module")
def collection(tmp_path_factory):
    root = tmp_path_factory.mktemp("mix-col") / "col"
    config = dict(ts.COLLECTION_CONFIG)
    config["goal_families"] = {
        "train": ["direct"],
        "development": ["direct", "question", "ratio_wording"],
        "blind_test": ["shorthand"],
    }
    config["count_boundary"] = {
        "lineages": 3,
        "seed": 9157031,
        "binding_accepted": [12, 15, 18],
        "families": ["direct"],
        "max_search": 400,
    }
    manifest = build_collection(dict(config), root, None, False)
    return root, manifest


def test_minimum_literal_parses_every_generator_wording():
    cases = {
        " Require 20 clean seconds per condition.": (20, "seconds"),
        " Require 40 clean seconds per condition.": (40, "seconds"),
        " Each condition needs at least 20 s of clean data.": (20, "seconds"),
        " Each condition needs at least 40 s of clean data.": (40, "seconds"),
        " Require >=40 s of clean data per condition.": (40, "seconds"),
        " Require 40 seconds or more of clean data per condition.": (40, "seconds"),
        " Each condition needs 40 s minimum of clean data.": (40, "seconds"),
        " Require 10 clean windows per condition.": (10, "windows"),
        " Require 20 clean windows per condition.": (20, "windows"),
        " Each condition needs at least ten clean 2-second windows.": (10, "windows"),
        " Each condition needs at least twenty clean 2-second windows.": (20, "windows"),
        " Use the default minimum amount of clean data.": (10, "windows"),
        " Use the protocol's default minimum of clean data.": (10, "windows"),
        " >=20 s clean per cond": (20, "seconds"),
        " >=40 s clean per cond": (40, "seconds"),
        " >=10 clean 2-s win ea": (10, "windows"),
        " >=20 clean 2-s win ea": (20, "windows"),
        " 40 s min each condition": (40, "seconds"),
        " protocol default minimum": (10, "windows"),
    }
    for clause, (amount, unit) in cases.items():
        parsed = parse_minimum_literal(f"Compare alpha power.{clause}")
        assert parsed == {"amount": amount, "unit": unit}, clause


def test_build_mix_selects_train_tasks_with_coverage(collection, tmp_path):
    root, manifest = collection
    out = tmp_path / "mix.json"
    mix = build_mix(root, out)
    expected_ids = {
        t["task_id"]
        for t in manifest["tasks"]
        if t["split"] == "train" and t["goal_family"] in manifest["goal_families"]["train"]
    }
    assert {t["task_id"] for t in mix["tasks"]} == expected_ids
    assert mix["coverage"]["train_tasks"] == len(expected_ids)
    for task in mix["tasks"]:
        assert task["request_class"] in {"answerable", "qc_abstention", "measured_abstention"}
        assert task["minimum"]["unit"] in {"seconds", "windows"}
        if task["request_class"] == "answerable":
            assert task["direction"] in {"first_higher", "second_higher", "within_resolution"}
        else:
            assert task["direction"] is None
    assert mix["collection_manifest_sha256"]
    assert mix["generator_version"] == manifest["generator_version"]
    assert mix["source_commit"] == manifest["source_commit"]
    mix_file = json.loads(out.read_text())
    assert mix_file["mix_sha256"] == mix["mix_sha256"]


def test_verify_recomputes_byte_identical(collection, tmp_path):
    root, _ = collection
    out = tmp_path / "mix.json"
    build_mix(root, out)
    verified = verify_mix(root, out)
    assert len(verified["tasks"]) == verified["coverage"]["train_tasks"]
    # tamper with the file
    data = json.loads(out.read_text())
    data["tasks"][0]["goal_family"] = "tampered"
    out.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="verify failed"):
        verify_mix(root, out)


def test_against_collection_detects_overlap(collection, tmp_path):
    root, _ = collection
    # the collection itself as an against-collection: non-train tasks exist only
    # if the collection has a development split; plant an overlap instead via a
    # second collection sharing a lineage is not needed -- check a planted freeze.
    mix = build_mix(root, None)
    fake_freeze = {
        "inputs": [
            {"task_id": mix["tasks"][0]["task_id"], "signal_sha256": "0" * 64},
        ]
    }
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps(fake_freeze))
    with pytest.raises(ValueError, match="shared_task_id"):
        build_mix(root, tmp_path / "mix.json", against_freezes=[freeze_path])


def test_against_collection_and_freeze_clean(collection, tmp_path):
    root, _ = collection
    # against the same collection: train tasks share nothing with non-train tasks
    out = tmp_path / "mix.json"
    mix = build_mix(root, out, against_collections=[root])
    entry = mix["isolation"]["against_collections"][0]
    assert entry["collection"] == str(root)
    assert all(not found for found in entry["checks"].values())


def test_held_out_marker_goal_is_rejected(collection, tmp_path):
    # goals are content-addressed so planting a marker is impractical; assert
    # the checker fires on a synthetic goal instead
    assert training_mix._HELD_OUT_MARKERS.search("compare over the pair O1")
    assert not training_mix._HELD_OUT_MARKERS.search(
        "Measure occipital alpha power and report the contrast for eyes-closed relative to eyes-open."
        " Require 20 clean seconds per condition."
    )


def test_sft_split_lineage_integrity(collection):
    root, _ = collection
    mix = build_mix(root, None)
    by_lineage = {}
    for task in mix["tasks"]:
        assert task["sft_split"] in {"sft_train", "sft_validation"}
        assert by_lineage.setdefault(task["lineage_id"], task["sft_split"]) == task["sft_split"]
    val_lineages = set(mix["sft_split"]["validation_lineages"])
    assert val_lineages == {t["lineage_id"] for t in mix["tasks"] if t["sft_split"] == "sft_validation"}


def test_sft_split_cb_pairs_stay_together(collection):
    root, _ = collection
    mix = build_mix(root, None)
    cb = [t for t in mix["tasks"] if t["count_boundary"]]
    assert cb, "test collection should have count-boundary tasks"
    by_lineage = {}
    for task in cb:
        assert by_lineage.setdefault(task["lineage_id"], task["sft_split"]) == task["sft_split"]
    cb_val = {t["lineage_id"] for t in cb if t["sft_split"] == "sft_validation"}
    assert len(cb_val) >= 1, "stratification must put at least one cb lineage in validation"


def test_sft_split_deterministic(collection):
    root, _ = collection
    a, b = build_mix(root, None), build_mix(root, None)
    assert a["mix_sha256"] == b["mix_sha256"]
    changed = build_mix(root, None, sft_split_seed=99)
    assert changed["sft_split"]["validation_lineages"] != a["sft_split"]["validation_lineages"]


def test_export_routes_by_sft_split_and_refuses_non_mix(collection, tmp_path):
    root, manifest = collection
    mix = build_mix(root, tmp_path / "mix.json")
    contract = ts.make_contract()
    picked = [t for t in mix["tasks"] if t["sft_split"] == "sft_train"][:4] + [
        t for t in mix["tasks"] if t["sft_split"] == "sft_validation"
    ][:2]
    paths = []
    for task_id in [t["task_id"] for t in picked]:
        case = load_public_case(root / "public", task_id)
        verifier = VerifierSpec.model_validate_json((root / "trusted" / "verifier" / f"{task_id}.json").read_text())
        traj = run_teacher_episode(root / "public", case, contract, ts.OracleMock(root), ts.REQUEST_TEMPLATE, 0)
        path = tmp_path / f"traj-{task_id}.json"
        path.write_text(json.dumps(traj))
        assert verify_trajectory(case, verifier, path, root / "public", contract).success
        paths.append(path)
    # a development task is not in the mix and must be refused
    dev_id = next(
        t["task_id"] for t in manifest["tasks"] if t["split"] == "development" and t["goal_family"] == "direct"
    )
    case = load_public_case(root / "public", dev_id)
    traj = run_teacher_episode(root / "public", case, contract, ts.OracleMock(root), ts.REQUEST_TEMPLATE, 0)
    dev_path = tmp_path / f"traj-{dev_id}.json"
    dev_path.write_text(json.dumps(traj))

    out = tmp_path / "sft"
    counts = export_sft_rows(paths + [dev_path], out, root, contract, mix_path=tmp_path / "mix.json")
    mani = json.loads((out / "manifest.json").read_text())
    assert mani["rejected"].get("not_in_mix") == 1
    assert mani["mix_sha256"] == mix["mix_sha256"]
    expected_train = sum(1 for t in picked if t["sft_split"] == "sft_train")
    expected_val = len(picked) - expected_train
    assert expected_val >= 1, "fixture should route at least one task to test.jsonl"
    assert counts["train"] == expected_train
    assert counts["test"] == expected_val
    assert mani["sft_split_counts"] == {"sft_train": expected_train, "sft_validation": expected_val}
    assert set(mani["sft_split_coverage"]) == {"sft_train", "sft_validation"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
