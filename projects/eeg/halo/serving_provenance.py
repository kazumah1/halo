"""Tie both arms on a static vLLM server to a verified Halo checkpoint."""

import json
import re
from argparse import ArgumentParser, Namespace
from hashlib import sha256
from pathlib import Path

import httpx

from halo.env import env_str
from halo.inference.openai_client import build_openai_client
from projects.eeg.halo.sft_checkpoint import verify_pilot_adapter

ADAPTER_ALIAS_PREFIX = "eeg-sft-"
PROVENANCE_KEY = "eeg_serving_checkpoint"
SAMPLING_SEED_KEY = "eeg_sampling_seed"


def add_provenance_args(parser: ArgumentParser) -> None:
    parser.add_argument("--checkpoint-bundle", type=Path, help="Verified checkpoint mounted at the server's path.")
    parser.add_argument("--checkpoint-receipt-sha256", help="Expected SHA-256 from the checkpoint freeze.")
    parser.add_argument("--checkpoint-base-alias", help="Base alias on the same static vLLM server.")


def checkpoint_provenance(receipt: dict, digest: str, base_alias: str) -> dict:
    return {
        "base_alias": base_alias,
        "adapter_alias": ADAPTER_ALIAS_PREFIX + digest,
        "base_model": receipt["base_model"],
        "model_revision": receipt["model_revision"],
        "checkpoint_receipt_sha256": digest,
        "training_inputs_sha256": receipt["training_inputs_sha256"],
        "step": receipt["step"],
    }


def sampling_metadata() -> dict:
    """Record the seed from Halo's actual request overlay for a checkpoint-backed eval."""
    body = json.loads(env_str("HALO_EVAL_EXTRA_BODY", "{}"))
    if body == {}:
        return {}
    if not isinstance(body, dict) or body.keys() != {"seed"} or type(body["seed"]) is not int or body["seed"] < 0:
        raise ValueError("Checkpoint-backed evaluation allows only a nonnegative integer seed in HALO_EVAL_EXTRA_BODY")
    return {SAMPLING_SEED_KEY: body["seed"]}


async def verify_served_checkpoint(args: Namespace, *, identify_server: bool = False) -> dict:
    """Check the local bundle and the two model cards on the benchmark server."""
    if not all((args.checkpoint_bundle, args.checkpoint_receipt_sha256, args.checkpoint_base_alias)):
        raise ValueError("Checkpoint provenance requires a bundle, receipt SHA-256 and base alias")
    if not (args.save_trajectories or args.trajectory_dir):
        raise ValueError("A checkpoint-backed evaluation must save its trajectories")
    if not args.base_url:
        raise ValueError("A checkpoint-backed evaluation requires an explicit server URL")
    digest = args.checkpoint_receipt_sha256
    bundle = args.checkpoint_bundle
    receipt = verify_pilot_adapter(bundle, digest)
    base_alias = args.checkpoint_base_alias
    provenance = checkpoint_provenance(receipt, digest, base_alias)
    adapter_alias = provenance["adapter_alias"]
    if base_alias == adapter_alias or args.model not in {base_alias, adapter_alias}:
        raise ValueError("Model alias does not select one arm of the checkpoint comparison")
    async with build_openai_client(args.base_url, args.api_key) as client:
        endpoint = client.base_url
        if identify_server and (endpoint.userinfo or endpoint.query or endpoint.fragment):
            raise ValueError("Use an inference endpoint without embedded credentials or URL parameters")
        response = await client.models.list(timeout=15)
        if identify_server:
            route = endpoint.path.rstrip("/").removesuffix("/v1") + "/version"
            version_response = await client.get(
                str(endpoint.copy_with(path=route)), cast_to=httpx.Response, options={"timeout": 15}
            )
            version = version_response.json().get("version")
            if not isinstance(version, str) or re.fullmatch(r"0\.32\.\d+", version) is None:
                raise ValueError("The diagnostic requires the pinned vLLM 0.32 server")
            provenance["vllm_version"] = version
            provenance["endpoint_sha256"] = sha256(str(endpoint).encode()).hexdigest()
    cards = {card.id: card.model_extra or {} for card in response.data}
    if len(cards) != len(response.data):
        raise ValueError("Serving endpoint advertised duplicate model aliases")
    base, adapter = cards.get(base_alias, {}), cards.get(adapter_alias, {})
    if base.get("root") != receipt["base_model"] or base.get("parent") is not None:
        raise ValueError("Serving endpoint base alias does not match the checkpoint's base model")
    if adapter.get("root") != str((bundle / "adapter").resolve()) or adapter.get("parent") != base_alias:
        raise ValueError("Serving endpoint adapter alias does not match the verified bundle and base alias")
    return provenance
