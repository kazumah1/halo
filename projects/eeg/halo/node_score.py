"""Check the pinned inputs and score a model on a node-local Halo vLLM deployment."""

import argparse
import json
import os
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

from projects.eeg.evaluation.matched_comparison import expected_outcomes, section4_metrics
from projects.eeg.halo.bundle import verify_pilot_bundle
from projects.eeg.halo.pilot_comparison import read_native_arm
from projects.eeg.halo.sealed_isolation import read_comparison_protocol, read_isolation_receipt
from projects.eeg.halo.serving_provenance import SAMPLING_SEED_KEY, checkpoint_provenance
from projects.eeg.halo.sft_checkpoint import verify_pilot_adapter


def verify_inputs(cohort: Path, expected_freeze: Path, bundle: Path, digest: str) -> tuple[dict, dict, dict]:
    freeze = json.loads(expected_freeze.read_bytes())
    if freeze.get("contract_version") != "v4":
        raise ValueError("Node scoring requires a frozen spectral v4 cohort")
    identity = verify_pilot_bundle(cohort, expected_freeze, split=freeze["split"])
    receipt = verify_pilot_adapter(bundle, digest)
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", receipt["base_model"]) or not re.fullmatch(
        r"[a-f0-9]{40}", receipt["model_revision"]
    ):
        raise ValueError("Receipt must reference a Hub model by its full revision")
    config = json.loads((cohort / "trusted/evaluation.yaml").read_bytes())
    if config["model_name_or_path"] != receipt["base_model"]:
        raise ValueError("The cohort and checkpoint name different base models")
    adapter_config = json.loads((bundle / "adapter/adapter_config.json").read_bytes())
    if not 0 < adapter_config["r"] <= 64:
        raise ValueError("Node scoring supports adapter ranks up to 64")
    return freeze, identity, receipt


def verify_sealed_run(args: argparse.Namespace, freeze: dict, cohort: dict, checkpoint: dict) -> dict:
    supplied = (args.protocol, args.protocol_sha256, args.isolation_receipt, args.training_inputs)
    if freeze["split"] != "blind_test":
        if any(supplied):
            raise ValueError("Sealed scoring inputs require a blind_test cohort")
        return {}
    if not all(supplied) or args.sampling_seed is None:
        raise ValueError(
            "Sealed node scoring requires the locked protocol, isolation receipt, training inputs and seed"
        )
    plan = read_comparison_protocol(args.protocol, args.protocol_sha256)
    if (
        plan["split"] != "blind_test"
        or plan["cohort_freeze_sha256"] != cohort["freeze_sha256"]
        or plan["base_alias"] != "eeg-base"
    ):
        raise ValueError("Locked protocol differs from the sealed cohort or node serving alias")
    if (
        not re.fullmatch(r"[a-f0-9]{40}", args.evaluator_commit or "")
        or plan.get("candidate_commit") != args.evaluator_commit
    ):
        raise ValueError("Node evaluator commit differs from the sealed protocol")
    if not any(
        (rep["receipt_sha256"], rep["training_seed"], rep["sampling_seed"])
        == (args.receipt_sha256, checkpoint["seed"], args.sampling_seed)
        for rep in plan["repetitions"]
    ):
        raise ValueError("Checkpoint and sampling seed are not paired in the locked protocol")
    if "sealed_isolation" not in plan:
        raise ValueError("Sealed node scoring requires a locked isolation receipt")
    isolation_sha256 = plan["sealed_isolation"]["sha256"]
    isolation = read_isolation_receipt(args.isolation_receipt, isolation_sha256, cohort)
    training_bytes = args.training_inputs.read_bytes()
    if sha256(training_bytes).hexdigest() != checkpoint["training_inputs_sha256"]:
        raise ValueError("Training inputs differ from the checkpoint receipt")
    if json.loads(training_bytes)["preflight_sha256"] != isolation["sft_preflight_sha256"]:
        raise ValueError("Checkpoint training data differs from the sealed isolation receipt")
    return {"sealed_protocol_sha256": args.protocol_sha256, "sealed_isolation_sha256": isolation_sha256}


def run_score(args: argparse.Namespace, freeze: dict, identity: dict, receipt: dict) -> dict:
    if not 0 <= args.sampling_seed < 2**63:
        raise ValueError("Sampling seed must be a nonnegative signed 64-bit integer")
    archive = args.output_dir
    arms = ("base", "trained") if args.arm == "pair" else (args.arm,)
    for arm in arms:
        for suffix in ("results.json", "trajectories.jsonl"):
            path = archive / f"{arm}-{suffix}"
            if path.exists():
                raise FileExistsError(path)
    provenance = checkpoint_provenance(receipt, args.receipt_sha256, "eeg-base")
    config = args.cohort / "trusted/evaluation.yaml"
    if json.loads(config.read_bytes())["environment_kwargs"]["public_root"] != str(args.cohort / "public"):
        raise ValueError("Mount the cohort at /pilot for the native evaluator")
    dataset = args.cohort / "trusted" / f"{freeze['split']}.jsonl"
    encoded = dataset.read_bytes()
    cases = expected_outcomes(args.cohort / "public", dataset)
    scores = {}
    settings = None
    for arm in arms:
        alias = provenance["base_alias" if arm == "base" else "adapter_alias"]
        cmd = [
            sys.executable,
            "-m",
            "projects.eeg.halo.evaluate",
            "--training_config",
            str(config),
            "--dataset",
            str(dataset),
            "--context_fields",
            "task_id",
            "--answer_field",
            "verifier_spec",
            "--id_field",
            "task_id",
            "--base_url",
            args.base_url,
            "--api_key",
            "node-local",
            "--model",
            alias,
            "--num_examples",
            "0",
            "--num_samples",
            "1",
            "--max_workers",
            "4",
            "--checkpoint-bundle",
            str(args.bundle),
            "--checkpoint-receipt-sha256",
            args.receipt_sha256,
            "--checkpoint-base-alias",
            provenance["base_alias"],
            "--output_path",
            str(archive / f"{arm}-results.json"),
            "--save_trajectories",
            str(archive / f"{arm}-trajectories.jsonl"),
        ]
        env = os.environ | {"HALO_EVAL_EXTRA_BODY": json.dumps({"seed": args.sampling_seed})}
        subprocess.run(cmd, env=env, check=True)
        metadata, outcomes, digests = read_native_arm(archive, freeze, encoded, provenance, arm)
        if metadata.get(SAMPLING_SEED_KEY) != args.sampling_seed or (settings is not None and metadata != settings):
            raise ValueError("Native archive does not match the sampling seed or paired settings")
        settings = metadata
        scores[arm] = {"archive_sha256": digests, **section4_metrics(outcomes, cases, list(cases))}
    return {
        "cohort": identity,
        "serving_checkpoint": provenance,
        "sampling_seed": args.sampling_seed,
        "scores": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--expected-freeze", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--evaluator-commit")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--isolation-receipt", type=Path)
    parser.add_argument("--training-inputs", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("preflight")
    preflight.add_argument("--sampling-seed", type=int)
    score = commands.add_parser("score")
    score.add_argument("--base-url", required=True)
    score.add_argument("--sampling-seed", type=int, required=True)
    score.add_argument("--arm", choices=("base", "trained", "pair"), required=True)
    score.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    freeze, identity, receipt = verify_inputs(args.cohort, args.expected_freeze, args.bundle, args.receipt_sha256)
    sealed = verify_sealed_run(args, freeze, identity, receipt)
    if args.command == "preflight":
        sys.stdout.write(f"{receipt['base_model']} {receipt['model_revision']}\n")
    else:
        output = args.output_dir / "score.json"
        if output.exists():
            raise FileExistsError(output)
        result = run_score(args, freeze, identity, receipt) | sealed
        with output.open("x") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")
