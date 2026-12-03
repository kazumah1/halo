"""The final paired score must aggregate exactly three matched training seeds."""

import json
from hashlib import sha256

import pytest

comparison = pytest.importorskip("projects.eeg.halo.repeated_comparison", exc_type=ModuleNotFoundError)


@pytest.fixture
def comparison_inputs(tmp_path, monkeypatch):
    freeze = tmp_path / "trusted/freeze.json"
    freeze.parent.mkdir()
    freeze.write_text('{"contract_version":"v4"}')
    (freeze.parent / "development.jsonl").write_text("mock dataset")
    freeze_digest = sha256(freeze.read_bytes()).hexdigest()
    identity = {"freeze_sha256": freeze_digest, "dataset_sha256": "dataset", "cases": 1}
    monkeypatch.setattr(comparison, "verify_pilot_bundle", lambda *_a, **_k: identity)
    cases = {
        "recording-a": {"family": "alpha_compare", "expected": "answerable", "recording": "a", "wording": "seconds"}
    }
    monkeypatch.setattr(comparison, "expected_outcomes", lambda *_a: cases)

    plan = {"split": "development", "cohort_freeze_sha256": freeze_digest, "base_alias": "base", "repetitions": []}
    receipts = {}
    for seed in (42, 43, 44):
        run = tmp_path / f"run-{seed}"
        run.mkdir()
        config = {
            "seed": seed,
            "data_seed": seed,
            "dataset": ["/audited/train"],
            "output_dir": str(run / "checkpoints"),
            "model_name_or_path": "base-model",
            "model_revision": "revision",
        }
        (run / "training.yaml").write_text(json.dumps(config))
        config_hash = sha256((run / "training.yaml").read_bytes()).hexdigest()
        (run / "inputs.json").write_text(
            json.dumps(
                {
                    "training_config_sha256": config_hash,
                    "contract_sha256": "v4",
                    "preflight_sha256": "preflight",
                    "splits": {"train": "train", "test": "test"},
                }
            )
        )
        digest = f"receipt-{seed}"
        receipts[digest] = {
            "base_model": "base-model",
            "model_revision": "revision",
            "step": 24,
            "seed": seed,
            "training_config_sha256": config_hash,
            "training_inputs_sha256": sha256((run / "inputs.json").read_bytes()).hexdigest(),
            "adapter": {"adapter_model.safetensors": f"unique-weights-{seed}"},
        }
        plan["repetitions"].append(
            {
                "run_inputs": run.name,
                "archive": f"archive-{seed}",
                "bundle": f"bundle-{seed}",
                "receipt_sha256": digest,
                "training_seed": seed,
                "sampling_seed": 1000 + seed,
            }
        )
    monkeypatch.setattr(comparison, "verify_pilot_adapter", lambda _bundle, digest: receipts[digest])

    def read_pair(_archive, _freeze, _dataset, provenance):
        seed = int(provenance["checkpoint_receipt_sha256"].split("-")[-1])
        answer = {"submitted": "ok", "tool_calls": 4, "invalid_tool_calls": 0, "truncated": False}
        return (
            {comparison.SAMPLING_SEED_KEY: 1000 + seed},
            {
                "base": {"recording-a": [answer | {"success": seed == 42}]},
                "trained": {"recording-a": [answer | {"success": seed != 42}]},
            },
            {},
        )

    monkeypatch.setattr(comparison, "read_matched_pair", read_pair)

    def run():
        protocol = tmp_path / "protocol.json"
        protocol.write_text(json.dumps(plan))
        return comparison.compare_repeated(tmp_path, freeze, protocol, sha256(protocol.read_bytes()).hexdigest())

    return run, plan, receipts


def test_repeated_score_gives_each_training_seed_one_vote(comparison_inputs):
    run, _, _ = comparison_inputs
    report = run()
    assert report["samples_per_case"] == {"base": 3, "trained": 3}
    assert report["primary"]["mean_difference"] == pytest.approx(1 / 3)
    assert [r["training_seed"] for r in report["repetitions"]] == [42, 43, 44]


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("duplicate_seed", "Three distinct nonnegative training_seed"),
        ("reused_weights", "reuses adapter weights"),
        ("wrong_sampler", "sampling seed differs"),
    ],
)
def test_rejects_repetition_identity_mismatches(comparison_inputs, mutation, reason):
    run, plan, receipts = comparison_inputs
    if mutation == "duplicate_seed":
        plan["repetitions"][1]["training_seed"] = 42
    elif mutation == "reused_weights":
        receipts["receipt-43"]["adapter"] = receipts["receipt-42"]["adapter"]
    else:
        plan["repetitions"][0]["sampling_seed"] = 17
    with pytest.raises(ValueError, match=reason):
        run()


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        (None, None),
        ("missing", "requires a locked isolation receipt"),
        ("digest", "differs from the locked digest"),
        ("overlap", "did not clear this exact cohort"),
        ("dataset", "did not clear this exact cohort"),
        ("preflight", "differs from the sealed isolation receipt"),
    ],
)
def test_repeated_sealed_score_requires_bound_isolation_receipt(comparison_inputs, tmp_path, mutation, reason):
    run, plan, _ = comparison_inputs
    plan["split"] = "blind_test"
    (tmp_path / "trusted/blind_test.jsonl").write_text("mock dataset")
    receipt = {
        "eligible": mutation != "overlap",
        "training_rows": 1,
        "counts": {"shared_goal": 1} if mutation == "overlap" else {},
        "sealed_cases": 1,
        "sealed_cases_with_shared_goal": int(mutation == "overlap"),
        "cohort_freeze_sha256": plan["cohort_freeze_sha256"],
        "cohort_dataset_sha256": "wrong dataset" if mutation == "dataset" else "dataset",
        "sft_preflight_sha256": "wrong preflight" if mutation == "preflight" else "preflight",
    }
    receipt_file = tmp_path / "sealed-isolation.json"
    receipt_file.write_text(json.dumps(receipt))
    digest = sha256(receipt_file.read_bytes()).hexdigest()
    if mutation != "missing":
        plan["sealed_isolation"] = {"path": receipt_file.name, "sha256": "wrong" if mutation == "digest" else digest}
    if reason is None:
        assert run()["sealed_isolation_sha256"] == digest
    else:
        with pytest.raises(ValueError, match=reason):
            run()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
