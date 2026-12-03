"""Evaluate the EEG tool policy using Halo's served-model evaluator."""

import argparse
import asyncio

from halo.entrypoints.generic_env_eval import run_generic_env_eval
from halo.log import configure_cli_logging
from projects.eeg.contracts.spectral_tools import EVAL_TURN_TOKEN_LIMIT
from projects.eeg.environment.native import register_eeg_environments
from projects.eeg.halo.serving_provenance import (
    PROVENANCE_KEY,
    add_provenance_args,
    sampling_metadata,
    verify_served_checkpoint,
)
from scripts.environments.inference.eval_env import parse_args


def main() -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    add_provenance_args(parser)
    args = parse_args(parser)
    if args.max_tokens is None:
        # Halo reserves a full uncapped turn from the remaining episode budget.
        args.max_tokens = EVAL_TURN_TOKEN_LIMIT
    metadata = {}
    if any((args.checkpoint_bundle, args.checkpoint_receipt_sha256, args.checkpoint_base_alias)):
        metadata = sampling_metadata() | {PROVENANCE_KEY: asyncio.run(verify_served_checkpoint(args))}
    register_eeg_environments()
    run_generic_env_eval(args, trajectory_metadata=metadata)


if __name__ == "__main__":
    main()
