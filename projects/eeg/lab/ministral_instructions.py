"""Follow-up screen of the same adapter with independently authored text-only requests."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from projects.eeg.lab import ministral_confirm as confirm
from projects.eeg.lab import ministral_general, program_run, task

ITEMS = Path(__file__).with_name("fresh_instructions.json")
LOCK = confirm.LOCK.with_name("instructions-lock.json")


def design():
    cases = json.loads(ITEMS.read_bytes(), object_pairs_hook=task.unique_object)
    if (
        Counter(c["category"] for c in cases) != dict.fromkeys(("extract", "order", "format", "filter"), 12)
        or len({c["id"] for c in cases}) != 48
        or len({c["question"] for c in cases}) != 48
    ):
        raise ValueError("Unexpected instruction screen")
    for c in cases:
        c["messages"] = [
            {"role": "system", "content": ministral_general._SYSTEM},
            {"role": "user", "content": c["question"]},
        ]
    return cases, list(confirm.jobs({}, cases))


def score(path):
    cases, jobs = design()
    values = {c["id"]: Counter() for c in cases}
    index = {c["id"]: c for c in cases}
    for row in program_run.verify(path, jobs):
        values[row["id"]][row["arm"]] += ministral_general.grade(index[row["id"]], row["text"])

    def report(group):
        d = np.array([[values[c["id"]][arm] for arm in ("base", "varied")] for c in group])
        return {
            "trials": 3 * len(group),
            "base": int(d[:, 0].sum()),
            "varied": int(d[:, 1].sum()),
            "gained": int((d[:, 1] > d[:, 0]).sum()),
            "lost": int((d[:, 1] < d[:, 0]).sum()),
        }

    rng = np.random.default_rng(0)
    out = {}
    draws = []
    for name in ("extract", "order", "format", "filter"):
        group = [c for c in cases if c["category"] == name]
        out[name] = report(group)
        deltas = [(values[c["id"]]["varied"] - values[c["id"]]["base"]) / 3 for c in group]
        draws.append(rng.choice(deltas, (10000, len(group))))
    return {
        "by_category": out,
        "overall": report(cases),
        "ci95": np.quantile(np.column_stack(draws).mean(axis=1), [0.025, 0.975]).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["generate", "score"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    cases, requests = design()
    if task.fingerprint([cases, requests]) != json.loads(LOCK.read_bytes())["sha256"]:
        raise ValueError("Instruction study changed")
    if args.mode == "generate":
        confirm.generate(args.adapter, args.path, requests=requests)
    else:
        sys.stdout.write(json.dumps(score(args.path), sort_keys=True, indent=2) + "\n")
