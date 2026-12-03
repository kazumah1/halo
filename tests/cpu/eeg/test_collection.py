import hashlib
import json
from pathlib import Path

import pytest

from projects.eeg.data.collection import build_collection
from projects.eeg.data.leakage import find_public_leaks
from projects.eeg.data.splits import assign_splits, find_split_contamination

CONFIG = {
    "family": "alpha_compare",
    "master_seed": 999,
    "n_lineages": 8,
    "variant_weights": {
        "clean": 3,
        "artifact_windows": 2,
        "supplied_flags": 2,
        "insufficient_windows": 1,
        "insufficient_metadata": 1,
        "matched_power": 1,
    },
    "requests_per_lineage": 2,
    "split_seed": 5,
    "goal_families": {
        "train": ["direct", "question"],
        "development": ["direct", "question", "ratio_wording"],
        "blind_test": ["direct"],
    },
    "twin_fraction": 1.0,
    "distractor_fraction": 0.5,
}


def _file_hashes(root: Path):
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_build_collection(tmp_path):
    out = tmp_path / "coll"
    manifest = build_collection(dict(CONFIG), out)
    assert manifest["tasks"]
    assert manifest["audit_findings"] == []
    lineage_ids = [f"lin-{i:04d}" for i in range(CONFIG["n_lineages"])]
    splits = assign_splits(lineage_ids, CONFIG["split_seed"])
    expected = {s for s in splits.values() if s != "blind_test"}
    assert set(manifest["counts"]["by_split"]) <= expected
    assert "blind_test" not in manifest["counts"]["by_split"]
    for name in ("train", "development"):
        ids = json.loads((out / "trusted" / "splits" / f"{name}.json").read_text())
        assert all(splits[t["lineage_id"]] == name for tid in ids for t in manifest["tasks"] if t["task_id"] == tid)
    assignments = json.loads((out / "private" / "assignments.json").read_text())
    assert len(assignments) >= 1
    twins = [t for t in manifest["tasks"] if t["relabel"]]
    bases = {t["lineage_id"] for t in twins}
    for lineage_id in bases:
        pair = [t for t in manifest["tasks"] if t["lineage_id"] == lineage_id]
        assert len({t["input_digest"] for t in pair}) == 1
    assert manifest["counts"]["relabelled"] == len(twins)
    allowed = set(sum((v for v in CONFIG["goal_families"].values()), []))
    assert all(t["goal_family"] in allowed for t in manifest["tasks"])
    provenance_records = [json.loads(p.read_text()) for p in (out / "private" / "provenance").glob("*.json")]
    assert not find_split_contamination(
        [
            {
                "task_id": r["case_spec"]["task_id"],
                "lineage_id": r["case_spec"]["lineage_id"],
                "split": r["case_spec"]["split"],
                "seed": r["case_spec"]["seed"],
                "input_digest": r["input_digest"],
                "signal_fingerprint": r["signal_fingerprint"],
            }
            for r in provenance_records
        ]
    )
    assert not find_public_leaks(out / "public", out / "private" / "provenance")


def test_replay_is_byte_identical_and_resumable(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    build_collection(dict(CONFIG), first)
    assignments_path = first / "private" / "assignments.json"
    build_collection(dict(CONFIG), second, json.loads(assignments_path.read_text()))
    assert _file_hashes(first / "public") == _file_hashes(second / "public")
    assert _file_hashes(first / "trusted") == _file_hashes(second / "trusted")

    # Resumable: an untouched third run skips existing outputs; a corrupted
    # signal is regenerated.
    before = _file_hashes(first)
    manifest = build_collection(dict(CONFIG), first, json.loads(assignments_path.read_text()))
    assert manifest["audit_findings"] == []
    assert _file_hashes(first) == before

    victim = next((first / "public").rglob("signal.npy"))
    victim.write_bytes(b"corrupted")
    build_collection(dict(CONFIG), first, json.loads(assignments_path.read_text()))
    assert _file_hashes(first / "public") == _file_hashes(second / "public")


def test_config_key_validation(tmp_path):
    with pytest.raises(ValueError):
        build_collection({"master_seed": 1}, tmp_path / "bad")


@pytest.mark.parametrize("filename", ["spectral_dev_v1.json", "erp_dev_v1.json"])
def test_official_configs_keep_challenge_phrasings_out_of_training(filename):
    config_path = Path(__file__).resolve().parents[3] / "projects/eeg/data/configs" / filename
    families = json.loads(config_path.read_bytes())["goal_families"]
    dev_only = {"question", "channel_explicit", "ratio_wording"}
    blind_only = {"shorthand", "narrative"}
    assert dev_only <= set(families["development"])
    assert blind_only <= set(families["blind_test"])
    assert not dev_only.intersection(families["train"] + families["blind_test"])
    assert not blind_only.intersection(families["train"] + families["development"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
