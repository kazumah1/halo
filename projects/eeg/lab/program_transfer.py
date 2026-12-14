"""Prospective named-code comparison after v1. Never execute score mode outside an offline scoring container."""

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from projects.eeg.lab import (
    frontier,
    program_blind,
    program_external,
    program_run,
    program_score,
    program_train,
    program_varied,
    run,
    task,
)

SEED = 485316
ARMS = ("base", "base_demo", "program", "varied")
MODES = ("plain", "dictionary")
LOCK = program_run.LOCK.with_name("varied-lock.json")


def chat(case, mode, demo=False):
    messages = program_train.messages(case, demo)
    if mode == "dictionary":
        # The whole schema is visible, including distractors. No requested slots or subject data.
        catalog = {key: sorted(case[key]) for key in ("conditions", "sites", "features")}
        messages[-1]["content"] += "\nAll stored labels in this table: " + task.encode(catalog)
    elif mode != "plain":
        raise ValueError("Unknown schema mode")
    return messages


def hosted():
    for model in frontier.MODELS:
        for case in program_blind.cases(SEED):
            body = frontier.payload(model, chat(case, "plain")) | {"max_tokens": program_run.CAP}
            yield program_run.key(case, model, 1, body), body


def design(root, seed):
    return list(program_blind.cases(seed)) + list(program_external.cases(root))


def lock(root):
    cases = design(root, SEED)
    return {
        "seed": SEED,
        "cases": task.fingerprint(cases),
        "training": task.fingerprint(list(program_varied.examples())),
        "messages": task.fingerprint([chat(c, m, d) for c in cases for m in MODES for d in (False, True)]),
        "hosted": task.fingerprint(list(hosted())),
        "sampling": run.SAMPLING | {"max_tokens": program_run.CAP},
        "seeds": list(run.SEEDS),
        "arms": list(ARMS),
    }


def jobs(root, first, second, mode, seed=SEED):
    if first == second or not all(re.fullmatch("eeg-sft-[a-f0-9]{64}", m) for m in (first, second)):
        raise ValueError("Use two distinct checkpoint aliases")
    if lock(root) != json.loads(LOCK.read_bytes()):
        raise ValueError("Study differs from frozen follow-up")
    for case in design(root, seed):
        for rep, sampling_seed in enumerate(run.SEEDS, 1):
            for arm in ARMS:
                body = run.SAMPLING | {
                    "model": {"program": first, "varied": second}.get(arm, "eeg-base"),
                    "messages": chat(case, mode, arm == "base_demo"),
                    "seed": sampling_seed,
                    "max_tokens": program_run.CAP,
                }
                yield program_run.key(case, arm, rep, body), body


def main(args):
    if args.hosted and (args.mode != "plain" or args.seed != SEED or args.action != "score"):
        raise ValueError("Only the original plain score has hosted controls")
    expected = jobs(args.root, args.program, args.varied, args.mode, args.seed)
    if args.action == "collect":
        headers = run.headers(args.url)
        with args.answers.open("x") as stream, ThreadPoolExecutor(32) as pool:
            for i, row in enumerate(pool.map(lambda job: run.generate(job, args.url, headers), expected), 1):
                stream.write(task.encode(row) + "\n")
                if i % 100 == 0:
                    stream.flush()
                    sys.stdout.write(f"{args.mode} {i}\n")
                    sys.stdout.flush()
    else:
        if not args.output:
            raise ValueError("Specify --output for scoring")
        records = list(program_run.verify(args.answers, expected))
        if args.hosted:
            records.extend(program_run.verify(args.hosted, hosted()))
        report = program_score.summarize(design(args.root, args.seed), records, local=ARMS, target="varied")
        with args.output.open("x") as stream:
            json.dump(report, stream, sort_keys=True, allow_nan=False, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "score"))
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("root", type=Path)
    parser.add_argument("program")
    parser.add_argument("varied")
    parser.add_argument("answers", type=Path)
    parser.add_argument("--hosted", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--seed", type=int, default=SEED)
    main(parser.parse_args())
