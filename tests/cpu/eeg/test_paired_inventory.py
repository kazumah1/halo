"""Tamper checks for model and training data receipts."""

import pytest

from projects.eeg.lab import paired_inventory as inv


def test_training_receipt_binds_split_order_and_weights():
    rows = [("train", {}, [i]) for i in range(2)]
    files = {
        "serving/checkpoint.json": "done",
        "serving/adapter/adapter_config.json": "config",
        "serving/adapter/adapter_model.safetensors": "weights",
        "state/training.yaml": "recipe",
        "state/preflight.json": "data",
        "state/trainer_state.json": "trainer",
    }
    complete = {"step": 256, "receipt_sha256": "done"}
    state = {
        "recipe_sha256": "recipe",
        "splits": {
            "train": {
                "rows": 2,
                "messages_sha256": inv.task.fingerprint([{"messages": f"[{i}]", "tools": "[]"} for i in range(2)]),
            },
            "test": {"rows": 0, "messages_sha256": inv.task.fingerprint([])},
        },
    }
    receipt = {
        "seed": 42,
        "step": 256,
        "model_revision": inv.ministral_confirm.model.REVISION,
        "training_config_sha256": "recipe",
        "preflight_sha256": "data",
        "trainer_state_sha256": "trainer",
        "adapter": {"adapter_config.json": "config", "adapter_model.safetensors": "weights"},
    }
    assert inv.verify_fit(rows, state, receipt, complete, files) == {"train": 2, "test": 0}
    with pytest.raises(ValueError, match="messages differ"):
        inv.verify_fit(rows[::-1], state, receipt, complete, files)
    for name in files:
        with pytest.raises(ValueError):
            inv.verify_fit(rows, state, receipt, complete, files | {name: "different"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
