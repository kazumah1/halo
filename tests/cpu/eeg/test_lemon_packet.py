"""Exercise local judge packaging without network, human recordings or inference."""

import json
import tarfile
from pathlib import Path

import pytest

from projects.eeg.transfer_study import lemon_packet as packet


@pytest.fixture
def study(tmp_path, monkeypatch):
    root = tmp_path / "lemon"
    archives = tmp_path / "archives"
    identity = {"freeze_sha256": packet.FREEZE}
    isolation = tmp_path / "isolation.json"
    isolation.write_text(json.dumps({"identity": identity, "overlaps": {"input_digest": 0}}))
    monkeypatch.setattr(packet.replay, "verify_panel", lambda *_: None)
    monkeypatch.setattr(packet, "verify_pilot_bundle", lambda *_: identity)
    monkeypatch.setattr(packet.report, "validate_arm", lambda *_: ({}, [], {}))
    sensitivity = [
        {"subject": s, "roi": "posterior4", "minimum": 20, "native": {}, "converted": {}} for s in packet.SUBJECTS
    ]
    paths = {
        "sensitivity.json": sensitivity,
        "pilot/trusted/development.jsonl": {},
        "frozen/freeze.json": {"inputs": [{"task_id": "t-1"}]},
    }
    for name, data in paths.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    for _, path in packet._entries(root, archives, isolation):
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text("{}")
    (root / "private.eeg").write_text("raw source")
    (archives / "provider.json").write_text("metadata")
    return root, archives, isolation


def test_packet_reproducible_and_bounded(tmp_path, study):
    target = tmp_path / "lemon.tar.gz"
    digest = packet.pack(*study, target)
    assert packet.pack(*study, tmp_path / "second.tar.gz") == digest
    with tarfile.open(target) as archive:
        assert all(item.isfile() and item.mode == 0o600 and item.mtime == 0 and not item.uname for item in archive)
        assert not any(name.endswith((".eeg", "provider.json")) for name in archive.getnames())
        assert len([name for name in archive.getnames() if name.endswith("trajectories.jsonl")]) == 9
    kit = tmp_path / "kit"
    packet.unpack(tmp_path, kit, expected=digest)
    sensitivity = json.loads((kit / packet.PANEL / "sensitivity.json").read_bytes())
    assert all("subject" not in row and row["lineage"] == f"lemon-{i:03d}" for i, row in enumerate(sensitivity, 1))
    with pytest.raises(FileExistsError):
        packet.unpack(tmp_path, kit, expected=digest)
    with pytest.raises(ValueError, match="differs from the release"):
        packet.unpack(tmp_path, tmp_path / "wrong", expected="0" * 64)
    assert not (tmp_path / "wrong" / packet.PANEL).exists()


def test_sensitive_or_incomplete_input_does_not_leave_a_packet(tmp_path, study):
    root, archives, _ = study
    target = tmp_path / "lemon.tar.gz"
    path = root / "data/trusted/pairs.json"
    path.write_text("Bearer private")
    with pytest.raises(ValueError, match="private metadata"):
        packet.pack(*study, target)
    assert not target.exists()
    path.write_text("{}")
    (archives / "1043/candidate/trained_checklist-score.json").unlink()
    with pytest.raises(ValueError, match="Unexpected packet source"):
        packet.pack(*study, target)
    assert not target.exists()


def test_mislabeled_participant_rejected(tmp_path):
    path = tmp_path / "sensitivity.json"
    path.write_text(json.dumps([{"subject": "wrong"}]))
    with pytest.raises(ValueError, match="participant"):
        packet._content(Path("cohorts/lemon/sensitivity.json"), path)


def test_archive_settings_must_match(tmp_path, study, monkeypatch):
    def differing_seed_settings(_folder, _arm, seed, *_args):
        return {"temperature": 0.2 if seed == 1042 else 0.4}, [], {}

    monkeypatch.setattr(packet.report, "validate_arm", differing_seed_settings)
    target = tmp_path / "lemon.tar.gz"
    with pytest.raises(ValueError, match="Inconsistent rollout settings"):
        packet.pack(*study, target)
    assert not target.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
