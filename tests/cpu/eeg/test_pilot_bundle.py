import json
from hashlib import sha256

import pytest

from projects.eeg.halo.bundle import build_pilot_bundle, verify_pilot_bundle
from projects.eeg.halo.freeze import freeze_collection_split, freeze_development
from projects.eeg.halo.smoke_inputs import build_smoke_inputs


@pytest.fixture
def frozen(tmp_path):
    source = tmp_path / "collection"
    build_smoke_inputs(source)
    trusted = source / "trusted"
    (trusted / "verifier").mkdir()
    (trusted / "splits").mkdir()
    (source / "private").mkdir()
    tasks = []
    for line in (trusted / "smoke.jsonl").read_text().splitlines():
        row = json.loads(line)
        task_id = row["task_id"]
        verifier = row["verifier_spec"]
        (trusted / "verifier" / f"{task_id}.json").write_text(verifier)
        tasks.append(
            {
                "task_id": task_id,
                "split": "development",
                "lineage_id": "fixture",
                "input_digest": json.loads(verifier)["input_digest"],
            }
        )
    (trusted / "splits/development.json").write_text(json.dumps([task["task_id"] for task in tasks]))
    (source / "private/manifest.json").write_text(
        json.dumps(
            {
                "source_commit": "1" * 40,
                "include_blind": False,
                "audit_findings": [],
                "tasks": tasks,
            }
        )
    )
    freeze = tmp_path / "frozen"
    freeze_development(source, freeze, minimum_cases=2)
    return source, freeze


def test_bundle_moves_frozen_bytes_without_provenance(frozen, tmp_path):
    source, freeze = frozen
    (source / "public/alpha_forward/private.txt").write_text("not an evaluator artifact")
    bundle = tmp_path / "bundle"
    build_pilot_bundle(source, freeze, bundle)
    moved = tmp_path / "moved"
    bundle.rename(moved)
    result = verify_pilot_bundle(moved, freeze / "freeze.json")
    assert result["cases"] == 2
    assert {p.name for p in moved.iterdir()} == {"public", "trusted"}
    assert {p.name for p in (moved / "public/alpha_forward").iterdir()} == {"case.json", "signal.npy"}
    config = json.loads((moved / "trusted/evaluation.yaml").read_text())
    assert config["environment_kwargs"]["public_root"] == "/pilot/public"
    assert (moved / "trusted/development.jsonl").read_bytes() == (freeze / "development.jsonl").read_bytes()


def test_bundle_verification_detects_mutated_evaluator_config(frozen, tmp_path):
    source, freeze = frozen
    bundle = tmp_path / "bundle"
    build_pilot_bundle(source, freeze, bundle)
    config = bundle / "trusted/evaluation.yaml"
    data = json.loads(config.read_bytes())
    data["max_turns"] += 1
    config.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="evaluation config"):
        verify_pilot_bundle(bundle, freeze / "freeze.json")


def test_v1_bundle_carries_explicit_contract_with_the_same_dataset_bytes(frozen, tmp_path):
    source, v0 = frozen
    v1 = tmp_path / "frozen-v1"
    manifest = freeze_development(source, v1, minimum_cases=2, contract_version="v1")
    assert manifest["contract_version"] == "v1"
    assert (v1 / "development.jsonl").read_bytes() == (v0 / "development.jsonl").read_bytes()
    bundle = tmp_path / "bundle-v1"
    build_pilot_bundle(source, v1, bundle)
    config = json.loads((bundle / "trusted/evaluation.yaml").read_bytes())
    assert config["environment_kwargs"] == {"public_root": "/pilot/public", "contract_version": "v1"}
    assert verify_pilot_bundle(bundle, v1 / "freeze.json")["cases"] == 2


def test_sealed_bundle_excludes_other_splits_and_requires_explicit_mode(frozen, tmp_path):
    source, _ = frozen
    manifest_file = source / "private/manifest.json"
    manifest = json.loads(manifest_file.read_bytes())
    for row in manifest["tasks"]:
        row["split"] = "blind_test"
    manifest["include_blind"] = True
    manifest["tasks"].append(
        {"task_id": "dev-only", "split": "development", "lineage_id": "other", "input_digest": "f" * 64}
    )
    manifest_file.write_text(json.dumps(manifest))
    (source / "public/dev-only").mkdir()
    (source / "public/dev-only/case.json").write_text("non-sealed fixture")

    output = tmp_path / "sealed-freeze"
    with pytest.raises(ValueError, match="non-blind"):
        freeze_development(source, output, minimum_cases=2)
    freeze_collection_split(source, output, split="blind_test", minimum_cases=2, contract_version="v4")
    bundle = tmp_path / "sealed-bundle"
    with pytest.raises(ValueError, match="requested evaluation split"):
        build_pilot_bundle(source, output, bundle)
    result = build_pilot_bundle(source, output, bundle, split="blind_test")
    assert set(result) == {"cases", "dataset_sha256", "freeze_sha256", "evaluation_config_sha256"}
    assert result["cases"] == 2
    assert {p.name for p in (bundle / "trusted").iterdir()} == {"blind_test.jsonl", "evaluation.yaml", "freeze.json"}
    assert not (bundle / "public/dev-only").exists()
    assert verify_pilot_bundle(bundle, output / "freeze.json", split="blind_test") == result

    payload = output / "blind_test.jsonl"
    rows = [json.loads(line) for line in payload.read_bytes().splitlines()]
    rows[0]["prompt"] += " Changed."
    payload.write_text("".join(json.dumps(row) + "\n" for row in rows))
    freeze_file = output / "freeze.json"
    tampered = json.loads(freeze_file.read_bytes()) | {"dataset_sha256": sha256(payload.read_bytes()).hexdigest()}
    freeze_file.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="row differs"):
        build_pilot_bundle(source, output, tmp_path / "tampered-bundle", split="blind_test")

    manifest["tasks"][-1]["input_digest"] = manifest["tasks"][0]["input_digest"]
    manifest_file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="across splits"):
        freeze_collection_split(source, tmp_path / "overlap", split="blind_test", minimum_cases=2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
