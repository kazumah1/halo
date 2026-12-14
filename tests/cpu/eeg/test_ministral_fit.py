"""Test the separate Ministral study without network access or model weights."""

import json
import re

import numpy as np
import pytest
import yaml
from safetensors.numpy import save_file

from projects.eeg.lab import ministral_fit as fit


def test_pinned_fit_uses_the_same_frozen_training_rows_and_one_epoch():
    recipe = yaml.safe_load(fit.RECIPE.read_bytes())
    assert recipe["model_name_or_path"] == "mistralai/Ministral-3-3B-Instruct-2512-BF16"
    assert recipe["model_revision"] == "ef287ce8b4b5f858eaf679e9d6402265beb8624f"
    assert recipe["train_on_completions_only"] and recipe["assistant_message_template"] == "[/INST]"
    assert recipe["save_steps"] == recipe["max_steps"] == recipe["eval_steps"] == 256
    assert recipe["seed"] == recipe["data_seed"] == 42
    assert recipe["dataset"] == [str(fit.STAGE / "dataset")]
    rows = fit._rows()
    assert (
        len(rows["train"])
        == 256 * recipe["gradient_accumulation_steps"] * recipe["per_device_train_batch_size"]
        == 1024
    )
    assert len(rows["test"]) == 64
    for split in rows.values():
        for row in split:
            assert [m["role"] for m in json.loads(row["messages"])] == ["system", "user", "assistant"]
            assert row["tools"] == "[]"


def test_labels_require_exact_suffix_and_no_user_loss():
    ignore = fit.LABEL_IGNORE_INDEX
    fit._check_labels([1, 2, 3, 4], [ignore, 2, 3, 4], [2, 3, 4])
    for labels in ([1, 2, 3, 4], [ignore, 2, 3, ignore], [ignore, 2, 4, 3]):
        with pytest.raises(ValueError, match="assistant"):
            fit._check_labels([1, 2, 3, 4], labels, [2, 3, 4])


def test_bad_tokenizer_rejected_before_model_loading(tmp_path):
    with pytest.raises(ValueError, match="seven pinned"):
        fit.prepare(tmp_path, {})


def test_only_complete_language_tower_adapters_pass(tmp_path):
    recipe = yaml.safe_load(fit.RECIPE.read_bytes())
    assert not re.fullmatch(recipe["lora_target_modules"], "model.vision_tower.layers.0.self_attn.q_proj")
    metadata = {
        "peft_type": "LORA",
        "base_model_name_or_path": recipe["model_name_or_path"],
        "revision": recipe["model_revision"],
        "r": recipe["lora_r"],
        "lora_alpha": recipe["lora_alpha"],
    }
    (tmp_path / "adapter_config.json").write_text(json.dumps(metadata))
    path = tmp_path / "adapter_model.safetensors"
    tensors = {}
    for layer in range(26):
        for projection in ("q", "k", "v", "o", "gate", "up", "down"):
            block = "self_attn" if len(projection) == 1 else "mlp"
            name = f"base_model.model.model.language_model.layers.{layer}.{block}.{projection}_proj"
            tensors[name + ".lora_A.weight"] = np.zeros((64, 1), dtype=np.float32)
            tensors[name + ".lora_B.weight"] = np.zeros((1, 64), dtype=np.float32)
    save_file(tensors, path)
    fit._check_adapter(tmp_path, recipe)
    tensors.popitem()
    save_file(tensors, path)
    with pytest.raises(ValueError, match="Incomplete"):
        fit._check_adapter(tmp_path, recipe)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
