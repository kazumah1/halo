"""Post-hoc label disclosure on the original 64 trial prompts. Weight and requests are fixed."""

import argparse
import json
import sys
from pathlib import Path

from projects.eeg.lab import epoch_study as study
from projects.eeg.lab import task

LOCK = study.LOCK.with_name("epoch-inventory.json")
WEIGHTS = "37bae6f239b0f115bb37794591734ce0ba6d3da92be58e82c5c90546f748e81f"


def requests(*, descending=False):
    pairs, _, jobs = study.locked()
    for key, body in jobs:
        i, _ = map(int, key["id"].split("-"))
        labels = sorted({r[1] for table in study.tables(i, pairs[i]) for r in table})
        if len(labels) != 2:
            raise ValueError("Expected two conditions")
        body["messages"][-1]["content"] += "\nComplete list of stored condition names: " + task.encode(
            labels[::-1] if descending else labels
        )
        key["request_sha256"] = task.fingerprint(body)
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["generate", "score"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--descending", action="store_true")
    args = parser.parse_args()
    jobs = requests(descending=args.descending)
    lock = LOCK.with_name("epoch-descending.json") if args.descending else LOCK
    if json.loads(lock.read_bytes()) != {"requests": task.fingerprint(jobs), "weights": WEIGHTS}:
        raise ValueError("Changed inventory control")
    if args.mode == "generate":
        study.confirm.generate(args.adapter, args.path, requests=jobs, retrained_sha256=WEIGHTS)
    else:
        result = study.score(args.path, hosted_requests=jobs)
        sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
