import json
from hashlib import sha256

import pytest

from projects.eeg.halo import release_inventory


def test_payload_pins_paths_and_bytes_but_allows_card_revisions(tmp_path, monkeypatch):
    inventory = {}
    for key in ("model", "data"):
        root = tmp_path / key
        root.mkdir()
        (root / "README.md").write_text("Draft")
        (root / "payload").write_bytes(b"bytes")
        inventory[f"{key}/payload"] = {"bytes": 5, "sha256": sha256(b"bytes").hexdigest()}
    monkeypatch.setattr(
        release_inventory, "PAYLOAD_SHA256", sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
    )
    model, data = tmp_path / "model", tmp_path / "data"
    assert release_inventory.verify_payload(model, data) == 2
    assert release_inventory.card_review(model)["draft_or_pending_text"]
    (model / "README.md").write_text("White Circle Halo Competition")
    assert release_inventory.verify_payload(model, data) == 2
    assert release_inventory.card_review(model)["mentions_competition"]
    (model / "payload").write_bytes(b"other")
    with pytest.raises(ValueError, match="modified payload"):
        release_inventory.verify_payload(model, data)
    (model / "payload").write_bytes(b"bytes")
    (data / ".hidden").write_text("extra")
    with pytest.raises(ValueError, match="extra"):
        release_inventory.verify_payload(model, data)


def test_rejects_symlink_before_following_it(tmp_path):
    (tmp_path / "link").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="symlink"):
        release_inventory.regular_files(tmp_path)


def test_evaluation_root_excludes_unlisted_files(tmp_path, monkeypatch):
    monkeypatch.setattr(release_inventory, "verify_payload", lambda *args: 26)
    (tmp_path / "README.md").write_text("Card")
    (tmp_path / "isolation.json").mkdir()
    (tmp_path / "cohort").mkdir()
    with pytest.raises(ValueError, match="regular isolation receipt"):
        release_inventory.verify_inventory(tmp_path, tmp_path, tmp_path / "cohort", standalone=False)
    (tmp_path / ".hidden").write_text("extra")
    with pytest.raises(ValueError, match="Evaluation root"):
        release_inventory.verify_inventory(tmp_path, tmp_path, tmp_path / "cohort", standalone=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
