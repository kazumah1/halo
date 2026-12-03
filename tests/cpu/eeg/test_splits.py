import hashlib

import numpy as np
import pytest

from projects.eeg.data.splits import assign_splits, find_split_contamination
from projects.eeg.generation.cases import build_signal_fingerprint


def _record(task_id, lineage_id, split, seed, digest=None, fingerprint=None):
    return {
        "task_id": task_id,
        "lineage_id": lineage_id,
        "split": split,
        "seed": seed,
        "input_digest": digest or hashlib.sha256(task_id.encode()).hexdigest(),
        "signal_fingerprint": fingerprint or hashlib.sha256(b"fp" + task_id.encode()).hexdigest(),
    }


def test_assign_splits_deterministic():
    lineages = [f"lin-{i}" for i in range(50)]
    assert assign_splits(lineages, 7) == assign_splits(lineages, 7)
    assert set(assign_splits(lineages, 7).values()) <= {"train", "development", "blind_test"}
    assert assign_splits(lineages, 7) != assign_splits(lineages, 8)


def test_assign_splits_stable_on_append():
    base = [f"lin-{i}" for i in range(20)]
    extended = base + ["lin-new"]
    first = assign_splits(base, 3)
    second = assign_splits(extended, 3)
    assert all(first[k] == second[k] for k in base)


def test_assign_splits_proportions():
    lineages = [f"lin-{i}" for i in range(3000)]
    counts = {name: 0 for name in ("train", "development", "blind_test")}
    for split in assign_splits(lineages, 42).values():
        counts[split] += 1
    assert abs(counts["train"] / 3000 - 0.70) < 0.03
    assert abs(counts["development"] / 3000 - 0.15) < 0.03
    assert abs(counts["blind_test"] / 3000 - 0.15) < 0.03


def test_assign_splits_rejects_duplicates():
    with pytest.raises(ValueError):
        assign_splits(["lin-a", "lin-a"], 1)


def test_contamination_clean_set_passes():
    records = [
        _record("t-1", "lin-1", "train", 10),
        _record("t-2", "lin-1", "train", 10),
        _record("t-3", "lin-2", "development", 20),
    ]
    assert find_split_contamination(records) == []


def test_contamination_lineage_in_two_splits():
    records = [
        _record("t-1", "lin-1", "train", 10),
        _record("t-2", "lin-1", "blind_test", 11),
    ]
    assert any("lin-1" in f for f in find_split_contamination(records))


def test_contamination_shared_digest_across_splits():
    digest = "ab" * 32
    records = [
        _record("t-1", "lin-1", "train", 10, digest=digest),
        _record("t-2", "lin-2", "development", 20, digest=digest),
    ]
    assert any("digest" in f for f in find_split_contamination(records))


def test_contamination_reused_seed_across_splits():
    records = [
        _record("t-1", "lin-1", "train", 10),
        _record("t-2", "lin-2", "development", 10),
    ]
    assert any("seed" in f for f in find_split_contamination(records))


def test_contamination_duplicate_task_id():
    records = [
        _record("t-1", "lin-1", "train", 10),
        _record("t-1", "lin-2", "development", 20),
    ]
    assert any("task_id" in f for f in find_split_contamination(records))


def test_contamination_fingerprint_collision_across_splits():
    shared_fp = hashlib.sha256(b"same-signal").hexdigest()
    records = [
        _record("t-1", "lin-1", "train", 10, fingerprint=shared_fp),
        _record("t-2", "lin-2", "blind_test", 20, fingerprint=shared_fp),
    ]
    assert any("fingerprint" in f for f in find_split_contamination(records))


def test_fingerprint_is_scale_and_sign_invariant(tmp_path):
    rng = np.random.default_rng(0)
    base = rng.standard_normal((4, 5000))
    assert build_signal_fingerprint(base) == build_signal_fingerprint(-3.7 * base)
    assert build_signal_fingerprint(base) != build_signal_fingerprint(rng.standard_normal((4, 5000)))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
