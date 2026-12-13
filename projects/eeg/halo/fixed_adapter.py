"""Score a single step-24 adapter across three sampling seeds on new synthetic pairs."""

import argparse
import json
import sys
from pathlib import Path

from projects.eeg.evaluation.pair_transfer import PAIR_TYPES, audit_pairs, load_cohort
from projects.eeg.halo.node_score import run_score, verify_inputs

RECEIPT = "b3cb2cd4535f56a2e7764bb91699d5ab3913c817117ad3878197136340681374"
SEEDS = (1042, 1043, 1044)
ARMS = ("base", "trained", "checklist")


def study_arms(cross_prompts):
    return (*ARMS, "trained_checklist") if cross_prompts else ARMS


def validate(cohort, freeze_file, pairs, bundle):
    freeze, identity, receipt = verify_inputs(cohort, freeze_file, bundle, RECEIPT)
    if freeze["split"] != "development" or receipt["seed"] != 42 or receipt["step"] != 24:
        raise ValueError("Expected fresh development data and the seed-42 step-24 adapter")
    dataset = (cohort / "trusted/development.jsonl").read_bytes()
    tasks = load_cohort(cohort / "public", dataset, json.loads(pairs.read_bytes()))
    audit = audit_pairs(tasks)
    if not audit["valid"] or audit["pair_types"] != dict.fromkeys(PAIR_TYPES, 8):
        raise ValueError("Expected eight complete, independent pairs per relation")
    return freeze, identity, receipt, tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "freeze", "pairs", "bundle"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--protected-hf-job", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--base-url")
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--cross-prompts", action="store_true")
    args = parser.parse_args()
    freeze, identity, receipt, _ = validate(args.cohort, args.freeze, args.pairs, args.bundle)
    sys.stdout.write(json.dumps(identity) + "\n")
    if args.check_only:
        return
    if not args.output:
        parser.error("Provide an empty destination with --output")
    args.output.mkdir(mode=0o700)
    for seed in SEEDS:
        directory = args.output / str(seed)
        directory.mkdir(mode=0o700)
        for arm in study_arms(args.cross_prompts):
            request = argparse.Namespace(
                arm=arm,
                cohort=args.cohort,
                bundle=args.bundle,
                receipt_sha256=RECEIPT,
                sampling_seed=seed,
                base_url=args.base_url,
                output_dir=directory,
                protected_hf_job=args.protected_hf_job,
            )
            score = run_score(request, freeze, identity, receipt)
            (directory / f"{arm}-score.json").write_text(json.dumps(score, indent=2) + "\n")


if __name__ == "__main__":
    main()
