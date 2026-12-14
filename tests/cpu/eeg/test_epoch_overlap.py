import pytest

from projects.eeg.lab import epoch_overlap as audit


def test_matching_and_training_only_vocabulary():
    assert audit.nearest({"x", "y"}, [({"x"}, 1), ({"y"}, 2)]) == (0.5, 1)
    assert audit.words("Pz, POWER! 15%") == ["pz", "power", "15"]
    predictor = audit.classifier([("foo", {"op": "a"}), ("bar", {"op": "b"})], "op")
    assert predictor("foo mystery") == "a"
    assert predictor("bar mystery") == "b"


def test_locked_questions_and_novel_combination():
    data = audit.analyze()
    assert data["training"]["examples"] == 1024
    assert data["validation"]["examples"] == 64
    for split in ("training", "validation"):
        assert data[split]["exact_tokens"] == data[split]["exact_plan"] == 0
    blocks = data["operations_only"]
    assert len(blocks) == 4 and {row["n"] for row in blocks.values()} == {16}
    assert blocks["power_peak"]["nearest"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
