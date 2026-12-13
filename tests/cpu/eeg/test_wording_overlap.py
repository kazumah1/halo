import json
from hashlib import sha256

import pytest

from projects.eeg.evaluation.wording_overlap import audit, checked


def test_rejects_modified_inputs(tmp_path):
    source = tmp_path / "data"
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Digest mismatch"):
        checked(source, sha256(b"original").hexdigest())


def test_wording_sensitivity_retains_counts_and_separates_reminders(tmp_path, monkeypatch):
    rows = {"messages": [{}, {"role": "user", "content": "Minimum 20 seconds\nRecording handle: r"}]}
    (tmp_path / "train.jsonl").write_text(json.dumps(rows))
    dataset = tmp_path / "items"
    items = [{"task_id": "a", "prompt": " MINIMUM 20  seconds "}, {"task_id": "b", "prompt": "Different"}]
    dataset.write_text("\n".join(map(json.dumps, items)))
    manifest = {"rows": {"train": {"sha256": sha256((tmp_path / "train.jsonl").read_bytes()).hexdigest()}}}
    original = checked
    monkeypatch.setattr(
        "projects.eeg.evaluation.wording_overlap.checked",
        lambda path, digest: json.dumps(manifest).encode() if path.name == "manifest.json" else original(path, digest),
    )
    report = {"cohort": {"dataset_sha256": sha256(dataset.read_bytes()).hexdigest(), "cases": 2}, "repetitions": []}
    for seed in range(3):
        folder = tmp_path / f"rep-{seed}"
        folder.mkdir()
        rep = {"training_seed": seed, "archive_sha256": {}}
        for arm in ("base", "trained"):
            cases = [{"id": k, "success": True, "info": {"eeg_submission_nudged": arm == "base"}} for k in "ab"]
            payload = "\n".join(map(json.dumps, [{}, *cases])).encode()
            (folder / f"{arm}-trajectories.jsonl").write_bytes(payload)
            rep["archive_sha256"][arm] = {"trajectories_sha256": sha256(payload).hexdigest()}
        report["repetitions"].append(rep)
    result = audit(tmp_path, dataset, tmp_path, report)
    for row in result["sensitivity"]:
        assert row["cases_retained"] == 1 and row["episodes_per_arm"] == 3
        assert row["base"] == {"success": 3, "without_reminder": 0}
        assert row["trained"] == {"success": 3, "without_reminder": 3}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
