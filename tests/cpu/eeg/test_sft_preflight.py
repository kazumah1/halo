"""Round-trip a verified export through the pinned Qwen tokenizer and Halo SFT loader."""

import json
import os
from hashlib import sha256
from pathlib import Path

import pytest

from projects.eeg.data.demonstrations import export_sft_rows, generate_demonstrations
from projects.eeg.data.export_contract import build_contract
from tests.cpu.eeg import _teacher_support as ts


class V4MockTeacher(ts.OracleMock):
    def complete(self, request):
        turn = super().complete(request)
        for call in turn.tool_calls:
            if call.function.name == "commit_plan":
                args = json.loads(call.function.arguments)
                plan = args["plan"]
                plan["minimum"] = {"amount": plan.pop("minimum_count"), "unit": "windows"}
                call.function.arguments = json.dumps(args)
        return turn


def test_training_only_export_uses_halo_loader_and_assistant_mask(tmp_path):
    tokenizer_dir = os.environ.get("HALO_EEG_QWEN_TOKENIZER_DIR")
    if not tokenizer_dir:
        pytest.skip("HALO_EEG_QWEN_TOKENIZER_DIR must point to the pinned local Qwen tokenizer")
    pytest.importorskip("torch")
    loader = pytest.importorskip("halo.data.sources.loading")
    preflight = pytest.importorskip("projects.eeg.halo.sft_preflight")
    pilot = pytest.importorskip("projects.eeg.halo.sft_pilot")

    collection = tmp_path / "collection"
    manifest = ts.build_small_collection(collection)
    ids = [row["task_id"] for row in manifest["tasks"] if row["split"] == "train"]
    contract = build_contract("v4")
    job = tmp_path / "teacher"
    summary = generate_demonstrations(
        job, collection, contract, V4MockTeacher(collection), ts.REQUEST_TEMPLATE, ids, 1
    )
    assert set(summary["accepted"]) == set(ids)
    export = tmp_path / "export"
    assert export_sft_rows(sorted((job / "trajectories").glob("*/*.json")), export, collection, contract) == {
        "train": len(ids),
        "test": 0,
    }
    output = tmp_path / "sft"
    report = preflight.build_sft_dataset(export, Path(tokenizer_dir), output, "v4", validation_lineages=2)
    assert report["splits"]["test"]["lineages"] == 2
    assert sum(split["rows"] for split in report["splits"].values()) == len(ids)
    assert all(split["assistant_tool_calls"] >= 3 * split["rows"] for split in report["splits"].values())
    dataset = loader.load_dataset_from_source(str(output))
    for split in ("train", "test"):
        assert all(json.loads(row["tools"]) == contract.tools for row in dataset[split])
    provenance = json.loads((export / "manifest.json").read_text())["provenance"]
    rows = (export / "train.jsonl").read_text().splitlines()
    validation = set(report["validation_lineage_ids"])
    assert [json.loads(row["messages"]) for row in dataset["test"]] == [
        json.loads(row)["messages"]
        for row, entry in zip(rows, provenance, strict=True)
        if entry["lineage_id"] in validation
    ]
    digest = sha256((output / "eeg-preflight.json").read_bytes()).hexdigest()
    run_dir = tmp_path / "pilot"
    cfg = pilot.prepare_pilot_config(output, digest, run_dir, seed=42, steps=24, save_every=4)
    assert cfg["dataset"] == [str(output)] and cfg["model_revision"] == report["recipe_model_revision"]
    assert cfg["gradient_accumulation_steps"] == 4 and cfg["save_steps"] == 4
    assert cfg["max_steps"] == 24 and cfg["push_to_hub"] is False
    saved_config = run_dir / "training.yaml"
    assert saved_config.is_file() and (run_dir / "inputs.json").is_file()

    tampered = tmp_path / "tampered"
    dataset["train"] = dataset["train"].select(list(reversed(range(len(dataset["train"])))))
    dataset.save_to_disk(tampered)
    (tampered / "eeg-preflight.json").write_bytes((output / "eeg-preflight.json").read_bytes())
    with pytest.raises(ValueError, match="train split differs"):
        pilot.prepare_pilot_config(tampered, digest, tmp_path / "bad-pilot", seed=42, steps=24, save_every=4)
    assert not (tmp_path / "bad-pilot").exists()
    rejected = tmp_path / "rejected"
    (export / "test.jsonl").write_text(rows[0] + "\n")
    with pytest.raises(ValueError, match="only training demonstrations"):
        preflight.build_sft_dataset(export, Path(tokenizer_dir), rejected, "v4", validation_lineages=2)
    assert not rejected.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
