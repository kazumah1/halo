"""Collect inert query text. Run the separate score mode only inside offline Docker."""

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from projects.eeg.lab import frontier, program_external, program_holdout, program_score, program_train, run, task

CAP = 768
DEFAULT_SEED = 312729
LOCK = Path(__file__).resolve().parents[3] / "agent-docs/eeg/transfer-study/program-lock.json"


def design(root, seed=DEFAULT_SEED):
    synthetic = list(program_holdout.cases(seed))
    external = list(program_external.cases(root))
    return synthetic, external


def hosted():
    for repetition in (1, 2, 3):
        for model in frontier.MODELS:
            for case in program_holdout.cases(DEFAULT_SEED):
                body = frontier.payload(model, program_train.messages(case)) | {"max_tokens": CAP}
                yield key(case, model, repetition, body), body


def key(case, arm, repetition, body):
    return {
        "arm": arm,
        "id": case["id"],
        "repetition": repetition,
        "request_sha256": task.fingerprint(body),
    }


def lock(root):
    synthetic, external = design(root)
    training = list(program_train.examples())
    return {
        "cases": task.fingerprint(synthetic),
        "external": task.fingerprint(external),
        "training": task.fingerprint(training),
        "prompts": task.fingerprint(
            [program_train.messages(c, demo) for c in synthetic + external for demo in (False, True)]
        ),
        "hosted": task.fingerprint(list(hosted())),
        "sampling": run.SAMPLING | {"max_tokens": CAP},
        "seeds": list(run.SEEDS),
    }


def jobs(root, alias, seed=DEFAULT_SEED):
    if not re.fullmatch("eeg-sft-[a-f0-9]{64}", alias):
        raise ValueError("Use the alias derived from the program receipt")
    if lock(root) != json.loads(LOCK.read_bytes()):
        raise ValueError("Study differs from the original lock")
    for panel in design(root, seed):
        for case in panel:
            for repetition, sampling_seed in enumerate(run.SEEDS, 1):
                for arm in program_score.LOCAL:
                    body = run.SAMPLING | {
                        "model": alias if arm.startswith("program") else "eeg-base",
                        "messages": program_train.messages(case, arm.endswith("_demo")),
                        "seed": sampling_seed,
                        "max_tokens": CAP,
                    }
                    yield key(case, arm, repetition, body), body


def collect(root, alias, output, url, seed=DEFAULT_SEED):
    auth = run.headers(url)
    with output.open("x") as stream, ThreadPoolExecutor(32) as pool:
        for i, row in enumerate(pool.map(lambda job: run.generate(job, url, auth), jobs(root, alias, seed)), 1):
            stream.write(task.encode(row) + "\n")
            if i % 100 == 0:
                stream.flush()
                sys.stdout.write(f"{i}\n")
                sys.stdout.flush()


def verify(path, expected):
    saved = path.read_bytes().splitlines()
    for line, (metadata, _) in zip(saved, expected, strict=True):
        row = json.loads(line, object_pairs_hook=task.unique_object)
        if any(row[k] != v for k, v in metadata.items()):
            raise ValueError(f"Response key mismatch at {metadata}")
        yield row


def score(root, alias, local, api, seed=DEFAULT_SEED):
    records = list(verify(local, jobs(root, alias, seed)))
    if api:
        if seed != DEFAULT_SEED:
            raise ValueError("Hosted requests use the original seed only")
        records.extend(verify(api, hosted()))
    synthetic, external = design(root, seed)
    return program_score.summarize(synthetic + external, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "score"))
    parser.add_argument("root", type=Path)
    parser.add_argument("alias")
    parser.add_argument("answers", type=Path)
    parser.add_argument("--hosted", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.mode == "collect":
        collect(args.root, args.alias, args.answers, args.url, args.seed)
    else:
        if not args.output:
            parser.error("Choose a new --output file for scores")
        results = score(args.root, args.alias, args.answers, args.hosted, args.seed)
        with args.output.open("x") as stream:
            json.dump(results, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
