import hashlib
import json

import pytest

from projects.eeg.halo.freeze import freeze_development, verify_frozen_development
from projects.eeg.halo.smoke_inputs import build_smoke_inputs


@pytest.fixture
def collection(tmp_path):
    source = tmp_path / "source"
    build_smoke_inputs(source)
    rows = [json.loads(line) for line in (source / "trusted/smoke.jsonl").read_text().splitlines()]
    trusted = source / "trusted"
    (trusted / "verifier").mkdir()
    (trusted / "splits").mkdir()
    (source / "private").mkdir()
    tasks = []
    for row in rows:
        task_id = row["task_id"]
        verifier = row["verifier_spec"]
        (trusted / "verifier" / f"{task_id}.json").write_text(verifier)
        tasks.append(
            {
                "task_id": task_id,
                "split": "development",
                "lineage_id": "same-lineage",
                "input_digest": json.loads(verifier)["input_digest"],
            }
        )
    (trusted / "splits/development.json").write_text(json.dumps([task["task_id"] for task in tasks]))
    manifest = {"source_commit": "1" * 40, "include_blind": False, "audit_findings": [], "tasks": tasks}
    (source / "private/manifest.json").write_text(json.dumps(manifest))
    return source, manifest


def test_freeze_binds_ordered_inputs_and_keeps_lineage_private(collection, tmp_path):
    source, _ = collection
    output = tmp_path / "freeze"
    manifest = freeze_development(source, output, minimum_cases=2)
    payload = (output / "development.jsonl").read_bytes()
    assert manifest["dataset_sha256"] == hashlib.sha256(payload).hexdigest()
    assert manifest["cases"] == 2
    assert manifest["lineages"] == 1
    assert b"same-lineage" not in payload
    assert all(set(json.loads(line)) == {"prompt", "task_id", "verifier_spec"} for line in payload.splitlines())
    assert verify_frozen_development(source, output) == manifest
    with pytest.raises(FileExistsError):
        freeze_development(source, output, minimum_cases=2)


def test_freeze_rejects_cross_split_signal(collection, tmp_path):
    source, manifest = collection
    manifest["tasks"].append(
        {
            "task_id": "other",
            "split": "train",
            "lineage_id": "other-lineage",
            "input_digest": manifest["tasks"][0]["input_digest"],
        }
    )
    (source / "private/manifest.json").write_text(json.dumps(manifest))
    output = tmp_path / "freeze"
    with pytest.raises(ValueError, match="across splits"):
        freeze_development(source, output, minimum_cases=2)
    assert not output.exists()


def test_verify_rejects_public_metadata_drift(collection, tmp_path):
    source, _ = collection
    output = tmp_path / "freeze"
    freeze_development(source, output, minimum_cases=2)
    case = source / "public/alpha_forward/case.json"
    case.write_bytes(case.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="public manifest"):
        verify_frozen_development(source, output)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
