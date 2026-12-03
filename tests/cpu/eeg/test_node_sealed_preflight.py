"""The node preflight must validate the sealed run before invoking the server."""

import json
from argparse import Namespace
from hashlib import sha256

import pytest

from projects.eeg.halo.node_score import verify_sealed_run


def _write(path, value):
    payload = json.dumps(value).encode()
    path.write_bytes(payload)
    return sha256(payload).hexdigest()


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        (None, None),
        ("missing_protocol", "requires the locked protocol"),
        ("changed_protocol", "SHA-256 differs"),
        ("wrong_protocol_cohort", "differs from the sealed cohort"),
        ("wrong_evaluator_commit", "evaluator commit differs"),
        ("wrong_sampling_seed", "sampling seed are not paired"),
        ("wrong_checkpoint", "sampling seed are not paired"),
        ("changed_isolation", "receipt differs from the locked digest"),
        ("unclean_isolation", "did not clear this exact cohort"),
        ("changed_training_inputs", "Training inputs differ from the checkpoint receipt"),
        ("wrong_preflight", "training data differs from the sealed isolation receipt"),
        ("development", "require a blind_test cohort"),
    ],
)
def test_sealed_node_preflight_binds_scoring_to_the_preregistered_run(tmp_path, mutation, error):
    cohort = {"freeze_sha256": "freeze", "dataset_sha256": "dataset", "cases": 10}
    freeze = {"split": "development" if mutation == "development" else "blind_test"}
    isolated = tmp_path / "isolation.json"
    unclean = mutation == "unclean_isolation"
    isolation_digest = _write(
        isolated,
        {
            "eligible": not unclean,
            "counts": {"shared_goal": 1} if unclean else {},
            "sealed_cases_with_shared_goal": int(unclean),
            "training_rows": 32,
            "sealed_cases": cohort["cases"],
            "cohort_freeze_sha256": cohort["freeze_sha256"],
            "cohort_dataset_sha256": cohort["dataset_sha256"],
            "sft_preflight_sha256": "preflight",
        },
    )
    plan = tmp_path / "protocol.json"
    plan_digest = _write(
        plan,
        {
            "split": "blind_test",
            "cohort_freeze_sha256": "other" if mutation == "wrong_protocol_cohort" else cohort["freeze_sha256"],
            "base_alias": "eeg-base",
            "candidate_commit": "a" * 40,
            "sealed_isolation": {"path": isolated.name, "sha256": isolation_digest},
            "repetitions": [
                {"training_seed": seed, "sampling_seed": 1000 + seed, "receipt_sha256": f"checkpoint-{seed}"}
                for seed in (42, 43, 44)
            ],
        },
    )
    training_inputs = tmp_path / "inputs.json"
    training_digest = _write(
        training_inputs, {"preflight_sha256": "other" if mutation == "wrong_preflight" else "preflight"}
    )
    modified = {"changed_protocol": plan, "changed_isolation": isolated, "changed_training_inputs": training_inputs}
    if mutation in modified:
        path = modified[mutation]
        path.write_bytes(path.read_bytes() + b"\n")
    args = Namespace(
        protocol=None if mutation == "missing_protocol" else plan,
        protocol_sha256=plan_digest,
        isolation_receipt=isolated,
        training_inputs=training_inputs,
        evaluator_commit=("b" if mutation == "wrong_evaluator_commit" else "a") * 40,
        receipt_sha256="checkpoint-43" if mutation == "wrong_checkpoint" else "checkpoint-42",
        sampling_seed=1043 if mutation == "wrong_sampling_seed" else 1042,
    )
    checkpoint = {"seed": 42, "training_inputs_sha256": training_digest}
    if error is None:
        assert verify_sealed_run(args, freeze, cohort, checkpoint) == {
            "sealed_protocol_sha256": plan_digest,
            "sealed_isolation_sha256": isolation_digest,
        }
    else:
        with pytest.raises(ValueError, match=error):
            verify_sealed_run(args, freeze, cohort, checkpoint)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
