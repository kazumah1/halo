"""Post-hoc transfer control with an example drawn only from the SFT training set."""

import argparse
import json
import sys
from pathlib import Path

from projects.eeg.lab import ministral_confirm, program_transfer, program_varied, query_transfer, task

LOCK = Path(__file__).resolve().parents[3] / "agent-docs/eeg/ministral/example-lock.json"


def example(mode):
    split, case, _ = next(iter(program_varied.examples()))
    if split != "train":
        raise ValueError("Demonstration must be a training request")
    user = program_transfer.chat(case, "dictionary")[-1]
    if mode == "summary":
        user["content"] += "\n" + query_transfer._GROUP
    answer = query_transfer.reference(mode, case)
    return case, [user, {"role": "assistant", "content": answer}]


def requests(mode):
    _, demo = example(mode)
    pairs, jobs = query_transfer._locked(mode)
    for key, body in jobs:
        body["messages"][1:1] = demo
        key["request_sha256"] = task.fingerprint(body)
    return pairs, jobs


def freeze():
    return {m: task.fingerprint(requests(m)[1]) for m in query_transfer.MODES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=["freeze", "generate", "score"])
    parser.add_argument("mode", choices=query_transfer.MODES, nargs="?")
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.op == "freeze":
        output = freeze()
    else:
        if freeze() != json.loads(LOCK.read_bytes()):
            raise ValueError("Demonstration protocol changed")
        _, jobs = requests(args.mode)
        if args.op == "generate":
            ministral_confirm.generate(args.adapter, args.path, requests=jobs)
            return
        output = query_transfer.score(args.mode, args.path, with_example=jobs)
    sys.stdout.write(json.dumps(output, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
