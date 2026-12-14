"""The replay must reject altered bytes before extracting model outputs."""

import pytest

from projects.eeg.lab import paired_replay


def test_replay_rejects_untrusted_data(tmp_path, monkeypatch):
    monkeypatch.setattr(paired_replay, "DOC", tmp_path)
    (tmp_path / "paired.sha256").write_text("0" * 64 + "  paired-data.tar.gz\n")
    archive = tmp_path / "paired-data.tar.gz"
    archive.write_bytes(b"untrusted")
    with pytest.raises(ValueError, match="Unexpected data archive"):
        paired_replay.answers(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
