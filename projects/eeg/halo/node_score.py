"""Check the pinned inputs and score a model on a node-local Halo vLLM deployment."""

import argparse
import json
import os
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

from projects.eeg.evaluation.checklist import checklist_provenance
from projects.eeg.evaluation.matched_comparison import expected_outcomes, section4_metrics
from projects.eeg.halo.bundle import verify_pilot_bundle
from projects.eeg.halo.pilot_comparison import ADAPTER_ARMS, CHECKLIST_ARMS, read_native_arm
from projects.eeg.halo.sealed_isolation import read_comparison_protocol, read_isolation_receipt
from projects.eeg.halo.serving_provenance import SAMPLING_SEED_KEY, checkpoint_provenance
from projects.eeg.halo.sft_checkpoint import verify_pilot_adapter

RELEASE_PROTOCOL = Path(__file__).resolve().parents[3] / "agent-docs/eeg/release/evidence/replay-protocol.json"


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


def endpoint_auth(base_url: str, *, protected_hf_job: bool, split: str) -> tuple[list[str], dict[str, str]]:
    """Use the HF proxy token through the environment when scoring a development cohort."""
    if not protected_hf_job:
        return ["--api_key", "node-local"], {}
    if split != "development":
        raise ValueError("Protected evaluation requires a development cohort and the HTTPS HF Jobs /v1 endpoint")
    return protected_hf_auth(base_url)


def protected_hf_auth(base_url: str) -> tuple[list[str], dict[str, str]]:
    """Construct authentication only for the provider's protected HTTPS Jobs proxy."""
    url = urlsplit(base_url)
    host = url.hostname or ""
    if (
        url.scheme != "https"
        or url.netloc != host
        or not re.fullmatch(r"[0-9a-f]+--[0-9]+\.hf\.jobs", host)
        or url.path.rstrip("/") != "/v1"
        or url.query
        or url.fragment
    ):
        raise ValueError("Protected evaluation requires the HTTPS HF Jobs /v1 endpoint")
    token = os.environ.get("EEG_HF_JOB_TOKEN", "").strip()
    if not token:
        raise ValueError("Set EEG_HF_JOB_TOKEN when using a protected HF Jobs endpoint")
    return [], {"OPENAI_API_KEY": token}


def verify_fresh_cohort(args: argparse.Namespace, cohort: dict) -> dict:
    """Admit a newly generated cohort without sealed inputs; raises for the sealed cohort or any sealed input."""
    if any((args.protocol, args.protocol_sha256, args.isolation_receipt, args.training_inputs)):
        raise ValueError("A fresh cohort takes no sealed scoring inputs; drop --fresh-cohort to score the sealed run")
    if cohort["freeze_sha256"] == json.loads(RELEASE_PROTOCOL.read_bytes())["cohort_freeze_sha256"]:
        raise ValueError("The sealed cohort is scored only under its locked protocol; drop --fresh-cohort")
    return {"fresh_cohort": True}


def run_score(
    args: argparse.Namespace,
    freeze: dict,
    identity: dict,
    receipt: dict,
    *,
    auth: tuple[list[str], dict[str, str]] | None = None,
) -> dict:
    if not 0 <= args.sampling_seed < 2**63:
        raise ValueError("Sampling seed must be a nonnegative signed 64-bit integer")
    auth_args, auth_env = (
        auth
        if auth is not None
        else endpoint_auth(
            args.base_url, protected_hf_job=getattr(args, "protected_hf_job", False), split=freeze["split"]
        )
    )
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
        alias = provenance["adapter_alias" if arm in ADAPTER_ARMS else "base_alias"]
        cmd = [
            sys.executable,
            "-m",
            "projects.eeg.halo.evaluate",
            *(["--checklist-control"] if arm in CHECKLIST_ARMS else []),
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
            *auth_args,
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
        env = os.environ.copy()
        env.pop("EEG_HF_JOB_TOKEN", None)
        if auth_env:
            env.pop("VLLM_API_KEY", None)
        env.update(auth_env, HALO_EVAL_EXTRA_BODY=json.dumps({"seed": args.sampling_seed}))
        subprocess.run(cmd, env=env, check=True)
        metadata, outcomes, digests = read_native_arm(archive, freeze, encoded, provenance, arm)
        if metadata.get(SAMPLING_SEED_KEY) != args.sampling_seed or (settings is not None and metadata != settings):
            raise ValueError("Native archive does not match the sampling seed or paired settings")
        settings = metadata
        scores[arm] = {"archive_sha256": digests, **section4_metrics(outcomes, cases, list(cases))}
    return {
        **({"checklist": checklist_provenance()} if args.arm in CHECKLIST_ARMS else {}),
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
    parser.add_argument("--fresh-cohort", action="store_true", help="Score a newly generated, unsealed cohort")
    commands = parser.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("preflight")
    preflight.add_argument("--sampling-seed", type=int)
    score = commands.add_parser("score")
    score.add_argument("--base-url", required=True)
    score.add_argument(
        "--protected-hf-job",
        action="store_true",
        help="Authenticate to the Hugging Face Jobs proxy with EEG_HF_JOB_TOKEN.",
    )
    score.add_argument("--sampling-seed", type=int, required=True)
    score.add_argument("--arm", choices=("base", "trained", "pair", "checklist"), required=True)
    score.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    freeze, identity, receipt = verify_inputs(args.cohort, args.expected_freeze, args.bundle, args.receipt_sha256)
    sealed = (
        verify_fresh_cohort(args, identity)
        if args.fresh_cohort
        else verify_sealed_run(args, freeze, identity, receipt)
    )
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
