"""Write analytical fixture cases and a local Halo evaluator contract."""

import argparse
import json
from pathlib import Path

from projects.eeg.contracts.erp_tools import EEG_SYSTEM_PROMPTS, ERP_CONTRACT_VERSION, EEGContractVersion
from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import AnalysisPlan, VerifierSpec
from projects.eeg.contracts.spectral_tools import TOKEN_LIMIT, TURN_LIMIT
from projects.eeg.fixtures.spectral import build_spectral_fixture


def build_smoke_inputs(root: Path) -> None:
    """Create a fresh development-only input directory."""
    root = root.resolve()
    root.mkdir(parents=True)
    public_root = root / "public"
    trusted = root / "trusted"
    trusted.mkdir()
    build_spectral_fixture(public_root)
    rows = []
    for task_id, contrast in (
        ("alpha_forward", ["eyes_closed", "eyes_open"]),
        ("alpha_reverse", ["eyes_open", "eyes_closed"]),
    ):
        case = load_public_case(public_root, task_id)
        if case.condition_map is None:
            raise ValueError("fixture lacks a condition map")
        plan = AnalysisPlan(
            protocol_id="alpha_welch_v0",
            roi_profile="posterior4",
            contrast=contrast,
            condition_map=case.condition_map,
            minimum_count=10,
            apply_supplied_flags=True,
        )
        verifier = VerifierSpec(
            task_id=task_id,
            input_digest=case.input_digest,
            registry_version=case.registry_version,
            required_plan=plan,
        )
        rows.append({"prompt": case.goal, "task_id": task_id, "verifier_spec": verifier.model_dump_json()})
    (trusted / "smoke.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    # JSON is a subset of YAML and keeps paths escaped without a writer dependency.
    (trusted / "eval.yaml").write_text(json.dumps(build_evaluation_config(public_root), indent=2) + "\n")


def build_evaluation_config(public_root: Path, *, contract_version: EEGContractVersion = "v0") -> dict:
    """Use one rollout contract for analytical smoke and pilot cases."""
    if contract_version not in EEG_SYSTEM_PROMPTS:
        raise ValueError(f"unknown EEG contract version: {contract_version}")
    environment_kwargs = {"public_root": str(public_root)}
    if contract_version != "v0":
        environment_kwargs["contract_version"] = contract_version
    return {
        "model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507",
        "environment_type": "eeg_erp" if contract_version == ERP_CONTRACT_VERSION else "eeg_spectral",
        "environment_kwargs": environment_kwargs,
        "max_turns": TURN_LIMIT,
        "rewards": [{"source": "environment"}],
        "rollout_max_tokens": TOKEN_LIMIT,
        "rollout_max_episode_tokens": TOKEN_LIMIT,
        "rollout_temperature": 0.2,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build_smoke_inputs(parser.parse_args().root)
