"""Reproduce a preregistered, three-seed spectral comparison from frozen native runs."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

import yaml

from projects.eeg.evaluation.matched_comparison import compare, expected_outcomes
from projects.eeg.halo.bundle import verify_pilot_bundle
from projects.eeg.halo.pilot_comparison import read_matched_pair
from projects.eeg.halo.sealed_isolation import read_comparison_protocol, read_isolation_receipt
from projects.eeg.halo.serving_provenance import SAMPLING_SEED_KEY, checkpoint_provenance
from projects.eeg.halo.sft_checkpoint import verify_pilot_adapter


def _training_identity(run: Path, receipt: dict) -> dict:
    config_bytes = (run / "training.yaml").read_bytes()
    inputs_bytes = (run / "inputs.json").read_bytes()
    if (
        sha256(config_bytes).hexdigest() != receipt["training_config_sha256"]
        or sha256(inputs_bytes).hexdigest() != receipt["training_inputs_sha256"]
    ):
        raise ValueError("Run settings or training inputs differ from the checkpoint receipt")
    config, inputs = yaml.safe_load(config_bytes), json.loads(inputs_bytes)
    if (
        inputs["training_config_sha256"] != receipt["training_config_sha256"]
        or (config.pop("seed"), config.pop("data_seed")) != (receipt["seed"], receipt["seed"])
        or config["model_revision"] != receipt["model_revision"]
        or config["model_name_or_path"] != receipt["base_model"]
    ):
        raise ValueError("Recorded seed or base model differs from the checkpoint receipt")
    for name in ("dataset", "output_dir"):
        config.pop(name)
    return {
        "recipe": config,
        "saved_step": receipt["step"],
        "contract_sha256": inputs["contract_sha256"],
        "preflight_sha256": inputs["preflight_sha256"],
        "splits": inputs["splits"],
    }


def _sealed_isolation(protocol: Path, plan: dict, cohort: dict) -> dict:
    if "sealed_isolation" not in plan:
        raise ValueError("Sealed comparison requires a locked isolation receipt")
    locked = plan["sealed_isolation"]
    return read_isolation_receipt(protocol.parent / locked["path"], locked["sha256"], cohort)


def verify_repeated_inputs(
    cohort: Path,
    expected_freeze: Path,
    protocol: Path,
    protocol_sha256: str,
) -> tuple[dict, dict, dict, bytes, dict, list[dict]]:
    """Check the complete three-seed input chain before scoring or reporting."""
    plan = read_comparison_protocol(protocol, protocol_sha256)
    split = plan["split"]
    cohort_identity = verify_pilot_bundle(cohort, expected_freeze, split=split)
    if cohort_identity["freeze_sha256"] != plan["cohort_freeze_sha256"]:
        raise ValueError("Cohort freeze differs from the preregistered comparison")
    isolation = _sealed_isolation(protocol, plan, cohort_identity) if split == "blind_test" else None
    freeze = json.loads(expected_freeze.read_bytes())
    if freeze.get("contract_version") != "v4":
        raise ValueError("The spectral comparison requires the frozen v4 contract")
    dataset = cohort / "trusted" / f"{split}.jsonl"
    encoded = dataset.read_bytes()
    cases = expected_outcomes(cohort / "public", dataset)

    training_settings, receipts, weight_digests = [], [], set()
    for rep in plan["repetitions"]:
        location = protocol.parent
        digest = rep["receipt_sha256"]
        receipt = verify_pilot_adapter(location / rep["bundle"], digest)
        if receipt["seed"] != rep["training_seed"]:
            raise ValueError("Checkpoint seed differs from the preregistered training seed")
        weight_digest = receipt["adapter"]["adapter_model.safetensors"]
        if weight_digest in weight_digests:
            raise ValueError("Repeated evaluation reuses adapter weights across training seeds")
        weight_digests.add(weight_digest)
        training_identity = _training_identity(location / rep["run_inputs"], receipt)
        if isolation is not None and training_identity["preflight_sha256"] != isolation["sft_preflight_sha256"]:
            raise ValueError("Checkpoint training data differs from the sealed isolation receipt")
        training_settings.append(training_identity)
        receipts.append(receipt)
    if any(settings != training_settings[0] for settings in training_settings[1:]):
        raise ValueError("Training recipe or audited dataset differs across checkpoint seeds")
    return plan, cohort_identity, freeze, encoded, cases, receipts


def compare_repeated(
    cohort: Path,
    expected_freeze: Path,
    protocol: Path,
    protocol_sha256: str,
) -> dict:
    """Validate three trained checkpoints and three matched sampling repetitions."""
    plan, cohort_identity, freeze, encoded, cases, receipts = verify_repeated_inputs(
        cohort, expected_freeze, protocol, protocol_sha256
    )
    pooled = {arm: {task_id: [] for task_id in cases} for arm in ("base", "trained")}
    sampling_settings, repetitions = [], []
    for rep, receipt in zip(plan["repetitions"], receipts, strict=True):
        location = protocol.parent
        digest = rep["receipt_sha256"]
        provenance = checkpoint_provenance(receipt, digest, plan["base_alias"])
        settings, outcomes, digests = read_matched_pair(location / rep["archive"], freeze, encoded, provenance)
        if settings.pop(SAMPLING_SEED_KEY, None) != rep["sampling_seed"]:
            raise ValueError("Native sampling seed differs from the preregistered repetition")
        sampling_settings.append(settings)
        for arm in pooled:
            for task_id in cases:
                pooled[arm][task_id].extend(outcomes[arm][task_id])
        seed_report = compare(outcomes["base"], outcomes["trained"], cases)
        repetitions.append(
            {
                "training_seed": rep["training_seed"],
                "sampling_seed": rep["sampling_seed"],
                "checkpoint": provenance,
                "archive_sha256": digests,
                "all": seed_report["groups"]["all"],
            }
        )
    if any(settings != sampling_settings[0] for settings in sampling_settings[1:]):
        raise ValueError("Native settings differ across sampling repetitions")
    return compare(pooled["base"], pooled["trained"], cases) | {
        "split": plan["split"],
        "cohort": cohort_identity,
        "protocol_sha256": protocol_sha256,
        "repetitions": repetitions,
        **({"sealed_isolation_sha256": plan["sealed_isolation"]["sha256"]} if plan["split"] == "blind_test" else {}),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--expected-freeze", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", type=Path)
    destination.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        verify_repeated_inputs(args.cohort, args.expected_freeze, args.protocol, args.protocol_sha256)
        sys.stdout.write("Three-seed evaluation inputs verified\n")
    else:
        result = compare_repeated(args.cohort, args.expected_freeze, args.protocol, args.protocol_sha256)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")
