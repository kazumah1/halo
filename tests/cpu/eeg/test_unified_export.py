"""Check all four dataset files against the unified release fingerprints."""

from hashlib import sha256

import pytest

from projects.eeg.lab import unified_export


def test_export_matches_dataset(tmp_path):
    output = tmp_path / "dataset"
    unified_export.export(output)
    assert {path.name: sha256(path.read_bytes()).hexdigest() for path in output.iterdir()} == {
        "train.jsonl": "c0bc1ab5fada66354e1da906459b18870297e93a2289e6821afe7058679cdf38",
        "validation.jsonl": "9c4bee14aa5a82526fe73e8b508ed84f0c70ab1a16c3c8c8d3d0db34aa51a6d6",
        "requests.jsonl": "e613d10f30f6bd82ecfba379e980ff98a0a6e1a8e2fcf5d37235474e47018d74",
        "fresh_instructions.json": "8e34b408153e2f282ee856c71dabe076f34f6a938fe07d9f80bd52dce42f174a",
    }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
