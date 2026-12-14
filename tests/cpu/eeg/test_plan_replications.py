"""Training replicas must match data and config, even with self-consistent receipts."""

import json
from hashlib import sha256

import pytest
import yaml

from projects.eeg.transfer_study import replications as study


@pytest.mark.parametrize("change", ["seed", "step", "lr", "split", "receipt"])
def test_isolated_training_changes(tmp_path, change):
    config = yaml.safe_load((study.STUDY / "training.yaml").read_text())
    inputs = json.loads((study.STUDY / "inputs.json").read_bytes())
    config.update(seed=44, data_seed=44)
    (tmp_path / "serving").mkdir()

    def save():
        cfg = yaml.safe_dump(config).encode()
        (tmp_path / "training.yaml").write_bytes(cfg)
        inputs["training_config_sha256"] = sha256(cfg).hexdigest()
        encoded = json.dumps(inputs).encode()
        (tmp_path / "inputs.json").write_bytes(encoded)
        record = {
            "seed": 44,
            "step": 64,
            "training_config_sha256": inputs["training_config_sha256"],
            "training_inputs_sha256": sha256(encoded).hexdigest(),
        }
        path = tmp_path / "serving/checkpoint.json"
        path.write_text(json.dumps(record))
        return path, record

    path, record = save()
    assert study.check_training(tmp_path, 44) == sha256(path.read_bytes()).hexdigest()
    if change == "lr":
        config["learning_rate"] *= 2
        save()
    elif change == "split":
        inputs["splits"]["train"] = "f" * 64
        save()
    else:
        record[{"step": "step", "seed": "seed", "receipt": "training_config_sha256"}[change]] = 42
        path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        study.check_training(tmp_path, 44)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
