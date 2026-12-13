"""The transfer builder emits fresh, reference-auditable v4 pairs."""

import json

import pytest

from projects.eeg.data import alpha_transfer
from projects.eeg.evaluation.pair_transfer import audit_pairs, load_cohort
from projects.eeg.halo.freeze import freeze_collection_split


def test_build_dev_pair_collection_is_deterministic(tmp_path, monkeypatch):
    monkeypatch.setattr(alpha_transfer, "_git_head", lambda: "a" * 40)
    key = b"test-only-alpha-transfer-key!!!!"
    first, second = tmp_path / "first", tmp_path / "second"
    for output in (first, second):
        alpha_transfer.build_development(key, output, per_type=1, against=[])
    for path in first.rglob("*"):
        if path.is_file():
            assert path.read_bytes() == (second / path.relative_to(first)).read_bytes()

    frozen = tmp_path / "frozen"
    freeze = freeze_collection_split(first, frozen, split="development", minimum_cases=6, contract_version="v4")
    manifest = json.loads((first / "trusted/pairs.json").read_bytes())
    cohort = load_cohort(first / "public", (frozen / "development.jsonl").read_bytes(), manifest)
    report = audit_pairs(cohort)
    assert (freeze["cases"], freeze["lineages"]) == (6, 3)
    assert report["pair_types"] == {"count_threshold": 1, "invariant": 1, "reversed": 1}
    assert report["valid"]

    with pytest.raises(ValueError, match="repeats an evaluator task identity"):
        alpha_transfer.build_development(key, tmp_path / "duplicate", per_type=1, against=[first])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
