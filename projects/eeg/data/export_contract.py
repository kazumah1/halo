"""Export the native EEG policy contract without loading Halo or torch."""

import argparse
import json
import sys
from pathlib import Path

from projects.eeg.contracts.spectral_tools import (
    SPECTRAL_TOOLS,
    SYSTEM_PROMPTS,
    TOKEN_LIMIT,
    TOOL_LIMIT,
    TURN_LIMIT,
    USER_TEMPLATE,
    SpectralContractVersion,
)
from projects.eeg.data.demonstrations import EpisodeContract, contract_sha256


def build_contract(contract_version: SpectralContractVersion = "v0") -> EpisodeContract:
    return EpisodeContract(
        system_prompt=SYSTEM_PROMPTS[contract_version],
        tools=[tool.openai_schema(contract_version) for tool in SPECTRAL_TOOLS],
        user_template=USER_TEMPLATE,
        tool_limit=TOOL_LIMIT,
        max_turns=TURN_LIMIT,
        max_generated_tokens=TOKEN_LIMIT,
        family="alpha_compare",
        contract_version=contract_version,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contract-version", choices=tuple(SYSTEM_PROMPTS), default="v0")
    args = parser.parse_args(argv)
    contract = build_contract(args.contract_version)
    payload = contract.model_dump() | {"contract_sha256": contract_sha256(contract)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(json.dumps({"contract_sha256": payload["contract_sha256"]}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
