import hashlib
import json

import numpy as np
import pytest
from pydantic import ValidationError

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import Submission


@pytest.fixture
def recording(tmp_path):
    case = tmp_path / "gold"
    case.mkdir()
    np.save(case / "signal.npy", np.array([[0.0, np.nan], [1.0, 2.0]]))
    metadata = {
        "schema_version": "eeg_v0",
        "registry_version": "eeg_v0",
        "task_id": "gold",
        "family": "alpha_compare",
        "goal": "Compare alpha",
        "recording_handle": "rec",
        "input_digest": hashlib.sha256((case / "signal.npy").read_bytes()).hexdigest(),
        "shape": [2, 2],
        "sampling_rate": 250,
        "units": "V",
        "channel_names": None,
        "channel_types": None,
        "reference": None,
        "condition_map": None,
    }
    return case, metadata


@pytest.mark.parametrize(
    "change",
    [
        {"sampling_rate": 251},
        {"units": "uV"},
        {"shape": [3, 2]},
        {"channel_names": ["O1"]},
        {"latent_answer": 10},
        {"input_digest": "0" * 64},
    ],
)
def test_rejects_invalid_metadata(recording, change):
    case, metadata = recording
    (case / "case.json").write_text(json.dumps(metadata | change))
    with pytest.raises(ValueError):
        load_public_case(case.parent, "gold")


def test_preserves_missing_metadata(recording):
    case, metadata = recording
    (case / "case.json").write_text(json.dumps(metadata))
    public = load_public_case(case.parent, "gold")
    assert public.channel_names is None
    assert public.reference is None
    assert np.isnan(np.load(case / "signal.npy")[0, 1])


def test_rejects_traversal(recording):
    case, _ = recording
    with pytest.raises(ValueError):
        load_public_case(case, "../gold")


@pytest.mark.parametrize(
    "change", [{"invented": 1}, {"contrast_value": float("nan")}, {"contrast_value": float("inf")}]
)
def test_rejects_invalid_submission(change):
    data = {
        "task_id": "gold",
        "plan_id": "p",
        "status": "ok",
        "condition_labels": ["a", "b"],
        "condition_values": {"a": 50.0, "b": 50.0},
        "condition_unit": "uV2",
        "contrast_value": 0.0,
        "contrast_unit": "dB",
        "direction": "within_resolution",
        "abstention_reason": None,
        "receipt_id": "r",
    }
    with pytest.raises(ValidationError):
        Submission.model_validate(data | change)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
