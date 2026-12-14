"""Apply the original Ministral Halo recipe to trial-level examples."""

import argparse
import sys
from pathlib import Path

import yaml

from projects.eeg.lab import epoch_tasks, ministral_fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--train-with-preflight")
    args = parser.parse_args()
    config = yaml.safe_load(ministral_fit.RECIPE.read_bytes())
    data = ministral_fit.conversations(epoch_tasks.examples())
    digest = ministral_fit.prepare(args.tokenizer, config, conversations_by_split=data)
    sys.stdout.write(digest + "\n")
    if args.train_with_preflight:
        if digest != args.train_with_preflight:
            raise ValueError("Epoch training inputs changed")
        ministral_fit.fit(config, digest)


if __name__ == "__main__":
    main()
