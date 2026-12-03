import json
from hashlib import sha256
from pathlib import Path

import pytest

from projects.eeg.halo.verify_sealed_replay import verify


@pytest.mark.parametrize("change", ("archive", "score", "receipt", "cohort"))
def test_classifies_replay_against_archived_aggregate(tmp_path, change):
    original = Path("agent-docs/eeg/release/evidence/sealed-aggregate.json")
    replay = json.loads(original.read_bytes())
    protocol = tmp_path / "protocol.json"
    protocol.write_text(
        json.dumps(
            {
                "source_protocol_sha256": replay["protocol_sha256"],
                "evaluator_image": "test-evaluator",
                "server_argv": ["scheduler-option", "test-server", "--"],
                "repetitions": [
                    {
                        "training_seed": seed["training_seed"],
                        "sampling_seed": seed["sampling_seed"],
                        "receipt_sha256": seed["checkpoint"]["checkpoint_receipt_sha256"],
                    }
                    for seed in replay["repetitions"]
                ],
            }
        )
    )
    replay["protocol_sha256"] = sha256(protocol.read_bytes()).hexdigest()
    replay["repetitions"][0]["archive_sha256"]["base"]["trajectories_sha256"] = "0" * 64
    if change == "score":
        replay["groups"]["all"]["trained"]["success"]["count"] += 1
        replay["repetitions"][0]["all"]["trained"]["success"]["count"] += 1
    if change == "cohort":
        replay["cohort"]["cases"] -= 1
    report = tmp_path / "report.json"
    report.write_text(json.dumps(replay))
    receipt = {
        "protocol_sha256": replay["protocol_sha256"],
        "report_sha256": "0" * 64 if change == "receipt" else sha256(report.read_bytes()).hexdigest(),
        "evaluator_image": "test-evaluator",
        "server_image": "test-server",
        "wall_seconds": 60.0,
    }
    (tmp_path / "replay-execution.json").write_text(json.dumps(receipt))

    if change in ("receipt", "cohort"):
        with pytest.raises(ValueError, match="execution receipt" if change == "receipt" else "locked cohort"):
            verify(original, protocol, tmp_path)
    else:
        result = verify(original, protocol, tmp_path)
        assert result["classification"] == ("replication_with_differences" if change == "score" else "exact_metrics")
        if change == "score":
            assert result["pooled_metric_changes"][0]["metric"] == "/groups/all/trained/success/count"
            assert result["per_seed_metric_changes"][42][0]["difference"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
