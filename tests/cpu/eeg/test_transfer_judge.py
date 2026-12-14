"""Guard the release packet, including anonymous downloads and fresh-cohort isolation."""

import io
import json
import sys
import tarfile
from hashlib import sha256

import pytest

from projects.eeg.transfer_study import blind, judge, judge_fresh
from projects.eeg.transfer_study.receipts import CANDIDATE, ORIGINAL


def test_receipts_and_command(tmp_path):
    assert sha256((judge.STUDY / "checkpoint.json").read_bytes()).hexdigest() == CANDIDATE
    plan = json.loads((judge.EVIDENCE / "replay-protocol.json").read_bytes())
    cmd = judge._server(plan, tmp_path)
    assert "127.0.0.1:8000:8000" in cmd
    assert cmd[cmd.index("--lora-modules") + 1 :] == [
        f"eeg-sft-{ORIGINAL}=/locked/original/serving/adapter",
        f"eeg-sft-{CANDIDATE}=/locked/candidate/serving/adapter",
    ]


@pytest.mark.parametrize("dataset", [True, False])
def test_unauthenticated_hub_download(tmp_path, monkeypatch, dataset):
    def check_url(url, timeout):
        prefix = "datasets/" if dataset else ""
        assert url == f"https://huggingface.co/{prefix}kazumah/halo-eeg-alpha/resolve/main/payload"
        assert timeout > 0
        return io.BytesIO(b"test")

    monkeypatch.setattr(judge, "urlopen", check_url)
    dst = tmp_path / "payload"
    judge._fetch("payload", dst, sha256(b"test").hexdigest(), None, dataset=dataset)
    assert dst.read_bytes() == b"test"


def test_reject_modified_download_before_extraction(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "STUDY", tmp_path)
    (tmp_path / "kit.sha256").write_text("0" * 64)
    (tmp_path / "kit.tar.gz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from the release"):
        judge.stage(tmp_path / "staged", tmp_path)


@pytest.mark.parametrize("name", ["../outside", "/outside"])
def test_reject_escaping_paths(tmp_path, monkeypatch, name):
    monkeypatch.setattr(judge, "STUDY", tmp_path)
    archive = tmp_path / "kit.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.addfile(tarfile.TarInfo(name))
    (tmp_path / "kit.sha256").write_text(sha256(archive.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="Unexpected kit entry"):
        judge.stage(tmp_path / "staged", tmp_path)


def test_fresh_seed_must_be_new(tmp_path):
    with pytest.raises(ValueError, match="fresh"):
        judge_fresh.build(tmp_path, blind.SEED)


def test_no_archived_shortcut_for_fresh_items(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["judge", "--audit", "--fresh-seed", "50", "--output", str(tmp_path / "study")])
    with pytest.raises(SystemExit) as exc:
        judge.main()
    assert exc.value.code == 2
    assert not (tmp_path / "study").exists()


def test_wording_supplement_cannot_replace_main_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "STUDY", tmp_path)
    archive = tmp_path / "wording.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.addfile(tarfile.TarInfo("existing"))
    (tmp_path / "wording.sha256").write_text(sha256(archive.read_bytes()).hexdigest())
    dest = tmp_path / "staged"
    dest.mkdir()
    (dest / "existing").write_text("checked")
    with pytest.raises(ValueError, match="Unexpected kit entry"):
        judge._unpack(dest, tmp_path, "wording")
    assert (dest / "existing").read_text() == "checked"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
