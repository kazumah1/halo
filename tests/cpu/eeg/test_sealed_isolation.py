"""Exercise the sealed isolation gate with synthetic stand-ins for both splits."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest

from projects.eeg.contracts.records import AnalysisPlan, VerifierSpec
from projects.eeg.evaluation.analytic import build_alpha_recording
from projects.eeg.evaluation.cases import write_public_case
from projects.eeg.halo.freeze import freeze_collection_split
from projects.eeg.halo.sealed_isolation import audit_sealed_isolation, main
from projects.eeg.halo.sealed_selection import audit_selection_goals

TRAIN_GOAL = "Compare alpha power, eyes closed versus eyes open. Require 20 clean seconds per condition."
SEALED_GOAL = "Estimate the alpha contrast for open and closed eyes. Require 20 clean seconds per condition."
CHANNELS = ("O1", "O2", "P3", "P4")


def _write_collection(root, task_id, recording, goal, split, lineage_id, seed):
    case = write_public_case(root / "public", task_id, recording, "alpha_compare", goal)
    plan = AnalysisPlan(
        protocol_id="alpha_welch_v0",
        roi_profile="posterior4",
        contrast=["eyes_closed", "eyes_open"],
        condition_map=case.condition_map,
        minimum_count=10,
        apply_supplied_flags=False,
    )
    verifier = VerifierSpec(
        task_id=task_id, input_digest=case.input_digest, registry_version=case.registry_version, required_plan=plan
    )
    verifiers = root / "trusted/verifier"
    verifiers.mkdir(parents=True)
    (verifiers / f"{task_id}.json").write_text(verifier.model_dump_json())
    manifest = root / "private/manifest.json"
    manifest.parent.mkdir()
    manifest.write_text(
        json.dumps(
            {
                "source_commit": "1" * 40,
                "config_sha256": ("3" if split == "blind_test" else "2") * 64,
                "include_blind": split == "blind_test",
                "audit_findings": [],
                "tasks": [
                    {
                        "task_id": task_id,
                        "split": split,
                        "input_digest": case.input_digest,
                        "lineage_id": lineage_id,
                        "seed": seed,
                    }
                ],
            }
        )
    )
    return sha256(manifest.read_bytes()).hexdigest()


def _inputs(tmp_path, collision=None):
    train = build_alpha_recording({"C1": 6.0, "C2": 10.0}, channels=CHANNELS)
    sealed = build_alpha_recording({"C1": 8.0, "C2": 10.0}, channels=CHANNELS)
    training_collection, sealed_collection, frozen, export = (
        tmp_path / name for name in ("training", "held-out", "frozen", "export")
    )
    collection_sha256 = _write_collection(
        training_collection, "train-case-001", train, TRAIN_GOAL, "train", "train-lineage", 100
    )
    _write_collection(
        sealed_collection,
        "sealed-case-001",
        replace(train, data=train.data * 2) if collision == "fingerprint" else sealed,
        TRAIN_GOAL.upper() if collision == "goal" else SEALED_GOAL,
        "blind_test",
        "train-lineage" if collision == "lineage" else "sealed-lineage",
        100 if collision == "seed" else 200,
    )
    freeze_collection_split(sealed_collection, frozen, split="blind_test", minimum_cases=1, contract_version="v4")

    export.mkdir()
    training_bytes = (json.dumps({"messages": [{"role": "user", "content": TRAIN_GOAL}], "tools": []}) + "\n").encode()
    (export / "train.jsonl").write_bytes(training_bytes)
    manifest = export / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "collection_manifest_sha256": collection_sha256,
                "rows": {"train": {"count": 1, "sha256": sha256(training_bytes).hexdigest()}},
                "provenance": [{"task_id": "train-case-001", "lineage_id": "train-lineage", "split": "train"}],
            }
        )
    )
    preflight = tmp_path / "preflight.json"
    preflight.write_text(json.dumps({"export_manifest_sha256": sha256(manifest.read_bytes()).hexdigest()}))
    return (
        export,
        training_collection,
        preflight,
        sha256(preflight.read_bytes()).hexdigest(),
        sealed_collection,
        frozen,
    )


@pytest.mark.parametrize(
    ("collision", "expected_counts"),
    [
        (None, {}),
        ("seed", {"shared_seed": 1}),
        ("lineage", {"shared_lineage": 1}),
        ("fingerprint", {"shared_signal_fingerprint": 1}),
        ("goal", {"shared_goal": 1}),
    ],
)
def test_sealed_gate_counts_only_confirmed_collisions(tmp_path, collision, expected_counts):
    report = audit_sealed_isolation(*_inputs(tmp_path, collision))
    assert report["eligible"] is (collision is None)
    assert report["training_rows"] == report["sealed_cases"] == 1
    assert report["counts"] == expected_counts
    assert report["sealed_cases_with_shared_goal"] == int(collision == "goal")
    assert report["training_collection_config_sha256"] == "2" * 64
    assert report["sealed_collection_config_sha256"] == "3" * 64
    assert "sealed-case-001" not in json.dumps(report)
    assert "train-case-001" not in json.dumps(report)
    assert TRAIN_GOAL not in json.dumps(report)


def test_sealed_gate_requires_the_exact_preflight_and_export(tmp_path):
    inputs = _inputs(tmp_path)
    export, _, preflight, digest, *_ = inputs
    preflight.write_bytes(preflight.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checkpoint's recorded preflight"):
        audit_sealed_isolation(*inputs)
    preflight.write_bytes(preflight.read_bytes().rstrip(b"\n"))
    assert sha256(preflight.read_bytes()).hexdigest() == digest
    manifest = export / "manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="data used for SFT preflight"):
        audit_sealed_isolation(*inputs)


@pytest.mark.parametrize("provenance", [{"split": "test"}, {"task_id": "absent"}, {"lineage_id": "other"}])
def test_sealed_gate_rejects_bad_export_provenance(tmp_path, provenance):
    inputs = _inputs(tmp_path)
    export, collection, preflight, _, sealed, frozen = inputs
    manifest_file = export / "manifest.json"
    manifest = json.loads(manifest_file.read_bytes())
    manifest["provenance"][0].update(provenance)
    manifest_file.write_text(json.dumps(manifest))
    preflight.write_text(json.dumps({"export_manifest_sha256": sha256(manifest_file.read_bytes()).hexdigest()}))
    with pytest.raises(ValueError, match="differs from the training split or lineage"):
        audit_sealed_isolation(
            export, collection, preflight, sha256(preflight.read_bytes()).hexdigest(), sealed, frozen
        )


@pytest.mark.parametrize("collision", [None, "goal"])
def test_teacher_selection_precheck_counts_shared_goals_without_exposing_cases(tmp_path, monkeypatch, collision):
    _, collection, _, _, sealed, frozen = _inputs(tmp_path, collision)
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"tasks": [{"task_id": "train-case-001"}]}))
    digest = sha256(selection.read_bytes()).hexdigest()

    def verified_inputs(path, selection_file, lock):
        assert (path, selection_file, lock) == (collection, selection, digest)
        return json.loads(selection.read_bytes())

    monkeypatch.setattr("projects.eeg.halo.sealed_selection.validate_selection", verified_inputs)
    report = audit_selection_goals(collection, selection, digest, sealed, frozen)
    assert report["selected_tasks"] == report["sealed_cases"] == 1
    assert report["sealed_cases_with_shared_goal"] == int(collision == "goal")
    assert report["teacher_selection_sha256"] == digest
    assert report["training_collection_config_sha256"] == "2" * 64
    assert report["sealed_collection_config_sha256"] == "3" * 64
    assert "sealed-case-001" not in json.dumps(report) and TRAIN_GOAL not in json.dumps(report)


def test_sealed_gate_cli_returns_failure_and_a_receipt(tmp_path, capsys, monkeypatch):
    args = _inputs(tmp_path, "goal")
    flags = (
        "--export",
        "--training-collection",
        "--preflight",
        "--preflight-sha256",
        "--sealed-collection",
        "--frozen",
    )
    output = tmp_path / "receipt.json"
    argv = [arg for flag, value in zip(flags, args, strict=True) for arg in (flag, str(value))]
    monkeypatch.setattr("sys.argv", ["sealed_isolation", *argv, "--output", str(output)])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 1
    assert output.read_text() == capsys.readouterr().out
    assert json.loads(output.read_text())["counts"] == {"shared_goal": 1}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
