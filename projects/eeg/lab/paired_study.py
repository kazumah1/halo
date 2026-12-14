"""Locked requests and synthetic tables for list-order and cohort transfer."""

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

from projects.eeg.lab import (
    epoch_inventory,
    epoch_tasks,
    paired_grade,
    program_run,
    run,
    task,
)
from projects.eeg.lab import ministral_confirm as confirm
from projects.eeg.lab import paired_tasks as paired

LOCK = Path(__file__).with_name("paired_lock.json")


@lru_cache
def design():
    tasks = {}
    # The same two hidden tables serve all wordings and both subtraction directions.
    for name, spec, text in paired.evaluation():
        tasks[name] = (spec, text)
    if len(tasks) != 704:
        raise ValueError("Expected 32 full question blocks")
    return tasks


@lru_cache
def tables(index):
    spec = design()[f"{index}-person-0-bare"][0]

    # Eighths are exactly representable. Otherwise a tied ERP peak can turn
    # positive by a few ulps when SQLite subtracts two rounded inputs.
    def block(i):
        return [
            (f"{i}-{pid}", condition, ch, trial, round(b * 10) / 8, round(r * 10) / 8, artifact)
            for pid, condition, ch, trial, b, r, artifact in epoch_tasks.rows(spec, 993000 + 8 * index + i)
        ]

    first = block(0)
    second = [row for i in range(1, 3 + index % 3) for row in block(i)]
    # Test insufficient, singleton and empty cohorts as well as well-supported ones.
    eligible = [p for p, x in epoch_tasks.reference(spec, first).items() if x is not None]
    if len(eligible) != 3:
        raise ValueError("Unexpected number of eligible people")
    return first, second, [r for r in first if r[0] not in eligible[1:]], [r for r in first if r[0] not in eligible]


def requests(arm="varied"):
    jobs = []
    for i, seed in enumerate(run.SEEDS, 1):
        for name, (_, text) in design().items():
            body = {
                "messages": [{"role": "user", "content": text}],
                "model": confirm.model.MODEL,
                "revision": confirm.model.REVISION,
                "max_new_tokens": 768,
                "seed": seed,
                "temperature": 0.2,
                "top_k": 0,
                "top_p": 1.0,
                "do_sample": True,
            }
            jobs.append((program_run.key({"id": name}, arm, i, body) | {"group": "sql"}, body))
    return jobs


def freeze():
    return {
        "training": {policy: task.fingerprint(list(paired.examples(policy))) for policy in paired.POLICIES},
        "tasks": task.fingerprint(design()),
        "tables": task.fingerprint([tables(i) for i in range(32)]),
        "requests": task.fingerprint(requests()),
        "base": task.fingerprint(requests("base")[:704]),
        "previous": epoch_inventory.WEIGHTS,
    }


def locked():
    if freeze() != json.loads(LOCK.read_bytes()):
        raise ValueError("Study inputs changed")


def audit():
    locked()
    counts = {}
    for policy in paired.POLICIES:
        rows = list(paired.examples(policy))
        targets = {q for _, q in design().values()}
        for i, (_, spec, chat) in enumerate(rows):
            if chat[0]["content"] in targets or not paired_grade.correct(
                chat[-1]["content"], spec, epoch_tasks.rows(spec, i)
            ):
                raise ValueError(f"Bad training row {policy} {i}")
        counts[policy] = len(rows)
    for name, (spec, _) in design().items():
        data = tables(int(name.split("-")[0]))
        if not all(paired_grade.correct(paired.gold(spec), spec, t) for t in data):
            raise ValueError(f"Gold failed {name}")
        if all(paired_grade.correct(paired.gold(paired.opposite(spec)), spec, t) for t in data):
            raise ValueError(f"Opposite passed {name}")
    return counts | {"gold": len(design()), "reverse_passed": 0}


def generate(serving, out, previous):
    locked()
    digest = (
        epoch_inventory.WEIGHTS
        if previous
        else json.loads((serving / "checkpoint.json").read_bytes())["adapter"]["adapter_model.safetensors"]
    )
    jobs = requests()
    if previous:
        jobs = requests("base")[:704] + jobs
    confirm.generate(serving / "adapter", out, requests=jobs, retrained_sha256=digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=["freeze", "audit", "generate", "export"])
    parser.add_argument("--serving", type=Path)
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--previous", action="store_true")
    parser.add_argument("--policy", choices=paired.POLICIES)
    args = parser.parse_args()
    if args.op == "generate":
        generate(args.serving, args.answers, args.previous)
    elif args.op == "export":
        locked()
        for record in paired.examples(args.policy):
            sys.stdout.write(task.encode(record) + "\n")
    else:
        sys.stdout.write(json.dumps(freeze() if args.op == "freeze" else audit(), indent=2, sort_keys=True) + "\n")
