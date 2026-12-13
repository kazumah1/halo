"""Reproduce matched spectral pilot metrics from the frozen cohort and native archives."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from projects.eeg.evaluation.matched_comparison import compare, episode_outcome, expected_outcomes
from projects.eeg.halo.bundle import verify_pilot_bundle
from projects.eeg.halo.native_artifacts import verify_native_artifacts
from projects.eeg.halo.serving_provenance import PROVENANCE_KEY, checkpoint_provenance
from projects.eeg.halo.sft_checkpoint import verify_pilot_adapter

ADAPTER_ARMS = {"trained", "trained_checklist"}
CHECKLIST_ARMS = {"checklist", "trained_checklist"}


def read_native_arm(
    archive: Path, freeze: dict, encoded: bytes, provenance: dict, arm: str
) -> tuple[dict, dict, dict]:
    """Validate one arm against its ordered inputs, exact endpoint alias and receipt."""
    alias = provenance["adapter_alias" if arm in ADAPTER_ARMS else "base_alias"]
    results = (archive / f"{arm}-results.json").read_bytes()
    trajectories = (archive / f"{arm}-trajectories.jsonl").read_bytes()
    valid = verify_native_artifacts(
        freeze, encoded, json.loads(results), trajectories, checklist_control=arm in CHECKLIST_ARMS
    )
    metadata, *episodes = [json.loads(line) for line in trajectories.splitlines()]
    if (
        metadata.pop(PROVENANCE_KEY, None) != provenance
        or metadata.pop("model") != alias
        or metadata["rollout"].pop("model_name", None) != alias
    ):
        raise ValueError(f"The {arm} archive does not match the verified checkpoint and serving alias")
    if valid["native_trajectories"] != freeze["cases"] or any(
        episode.get("generation_error") is not None or type(episode.get("success")) is not bool for episode in episodes
    ):
        raise ValueError(f"The {arm} archive is missing graded native episodes")
    return (
        metadata,
        {episode["id"]: [episode_outcome(episode)] for episode in episodes},
        {"results_sha256": sha256(results).hexdigest(), "trajectories_sha256": sha256(trajectories).hexdigest()},
    )


def read_matched_pair(archive: Path, freeze: dict, encoded: bytes, provenance: dict) -> tuple[dict, dict, dict]:
    """Read one matched pair and bind both native archives to the adapter receipt."""
    base_settings, base, base_digests = read_native_arm(archive, freeze, encoded, provenance, "base")
    trained_settings, trained, trained_digests = read_native_arm(archive, freeze, encoded, provenance, "trained")
    if base_settings != trained_settings or provenance["base_alias"] == provenance["adapter_alias"]:
        raise ValueError("The two pilot arms must use distinct aliases and matched settings")
    return base_settings, {"base": base, "trained": trained}, {"base": base_digests, "trained": trained_digests}


def compare_pilot(
    cohort: Path, expected_freeze: Path, archive: Path, bundle: Path, receipt_sha256: str, base_alias: str
) -> dict:
    receipt = verify_pilot_adapter(bundle, receipt_sha256)
    provenance = checkpoint_provenance(receipt, receipt_sha256, base_alias)
    verify_pilot_bundle(cohort, expected_freeze)
    frozen = cohort / "trusted"
    freeze = json.loads((frozen / "freeze.json").read_bytes())
    dataset = frozen / "development.jsonl"
    if freeze.get("contract_version") != "v4":
        raise ValueError("The spectral SFT pilot requires a frozen v4 development cohort")
    _, outcomes, digests = read_matched_pair(archive, freeze, dataset.read_bytes(), provenance)
    cases = expected_outcomes(cohort / "public", dataset)
    return compare(outcomes["base"], outcomes["trained"], cases) | {
        "serving_checkpoint": provenance,
        "dataset_sha256": freeze["dataset_sha256"],
        "archive_sha256": digests,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--expected-freeze", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--base-alias", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = compare_pilot(
        args.cohort, args.expected_freeze, args.archive, args.bundle, args.receipt_sha256, args.base_alias
    )
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
