"""Replay the motivating failure and transfer to local imagery epochs. Generation never reads EEG."""

import argparse
import gc
import json
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from projects.eeg.lab import (
    epoch_inventory,
    epoch_study,
    epoch_tasks,
    ministral_confirm,
    ministral_general,
    paired_grade,
    paired_study,
    paired_tasks,
    program_run,
    program_score,
    task,
)

LOCK = Path(__file__).with_name("paired_transfer_lock.json")
QUESTIONS = {
    "person": "Return each participant's contrast.",
    "variance": "Across participants give the sample variance of these contrasts.",
    "se": "Across participants compute the standard error of the average contrast.",
    "interval": "Give the normal approximation 95% interval for the group mean contrast.",
    "positive": "What proportion of eligible participants has a strictly positive contrast?",
}


def imagery():
    grid = product(("C3", "C4", "Cz"), (10, 16), (100, 150), ("mean", "peak"))
    for i, (channel, minimum, limit, summary) in enumerate(grid):
        for report, follow in QUESTIONS.items():
            for direction, order in product(range(2), repeat=2):
                names = ["left", "right"]
                a, b = names[:: -1 if direction else 1]
                spec = {
                    "channel": channel,
                    "minimum": minimum,
                    "limit": limit,
                    "summary": summary,
                    "metric": "power",
                    "first": a,
                    "second": b,
                    "report": report,
                }
                question = (
                    f"For hand imagery at {channel}, compare {a} minus {b} using the {summary} "
                    f"of per-trial percent power changes. Allow at most {limit} microvolts "
                    f"of artifact and require at least {minimum} usable trials per cue. {follow}"
                )
                text = paired_tasks.prompt(spec, question, names[:: -1 if order else 1])
                yield f"{i}-{report}-{direction}-{order}", spec, text


def design():
    body = paired_study.requests()[0][1]
    motor = []
    for name, _, text in imagery():
        request = body | {"messages": [{"role": "user", "content": text}]}
        motor.append((program_run.key({"id": name}, "varied", 1, request) | {"group": "sql"}, request))
    tasks = {
        "plain": epoch_study.locked()[2],
        "ascending": epoch_inventory.requests(),
        "descending": epoch_inventory.requests(descending=True),
        "motor": motor,
        "general": ministral_confirm.jobs({}, ministral_general.cases()),
    }
    return {k: [(key, body) for key, body in jobs if key["arm"] == "varied"] for k, jobs in tasks.items()}


def freeze():
    return {name: task.fingerprint(jobs) for name, jobs in design().items()} | {
        "imagery": task.fingerprint(list(imagery())),
        "general_keys": task.fingerprint(ministral_general.cases()),
    }


def generate(serving, root, previous):
    if previous:
        digest = epoch_inventory.WEIGHTS
    else:
        receipt = json.loads((serving / "checkpoint.json").read_bytes())
        digest = receipt["adapter"]["adapter_model.safetensors"]
    for name, jobs in design().items():
        if previous and name in ("plain", "ascending", "descending"):
            continue
        ministral_confirm.generate(serving / "adapter", root / f"{name}.jsonl", requests=jobs, retrained_sha256=digest)
        gc.collect()


def _status(row, spec, tables):
    if row["finish"] != "stop":
        return "length"
    sql = program_score._strip(row["text"])
    for status, target in (("ok", spec), ("reverse", paired_tasks.opposite(spec))):
        if all(paired_grade.correct(sql, target, table) for table in tables):
            return status
    return "miss"


def score(root, epochs):
    pairs = epoch_study.locked()[0]
    results = defaultdict(Counter)
    transitions = defaultdict(dict)
    probes = {c["id"]: c for c in ministral_general.cases()}
    cases = {name: spec for name, spec, _ in imagery()}
    blocks = defaultdict(list)
    counts = {}
    for name, jobs in design().items():
        for row in program_run.verify(root / f"{name}.jsonl", jobs):
            key = row["id"]
            if name == "general":
                case = probes[key]
                passed = row["finish"] == "stop" and ministral_general.grade(case, row["text"])
                results[case["category"]].update(total=1, correct=int(passed))
            elif name == "motor":
                spec = cases[key]
                group = "motor_" + spec["report"]
                block = key.split("-")[0]
                if block not in counts:
                    counts[block] = sum(x is not None for x in epoch_tasks.reference(spec, epochs).values())
                status = _status(row, spec, [epochs])
                results[group][status] += 1
                blocks[group, block].append(status)
            else:
                i, j = map(int, key.split("-"))
                spec = pairs[i][j] | {"report": "person"}
                status = _status(row, spec, epoch_study.tables(i, pairs[i]))
                results[name][status] += 1
                if name != "plain":
                    aligned = (spec["first"] < spec["second"]) == (name == "ascending")
                    side = "aligned" if aligned else "opposed"
                    results[side][status] += 1
                    transitions[key][side] = status
                    literal = "other"
                    if row["finish"] == "stop":
                        for label, target in (("exact", spec), ("reversed", paired_tasks.opposite(spec))):
                            if row["text"] == epoch_tasks.gold(target):
                                literal = label
                    transitions[key]["literal_" + side] = literal
    for record in transitions.values():
        for prefix in ("", "literal_"):
            results[prefix + "transitions"][record[prefix + "aligned"] + "->" + record[prefix + "opposed"]] += 1
    for (group, _), statuses in blocks.items():
        results[group]["complete"] += int(statuses == ["ok"] * 4)
    return dict(results) | {"eligible": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("freeze", "generate", "score"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--serving", type=Path)
    parser.add_argument("--epochs", type=Path)
    parser.add_argument("--previous", action="store_true")
    args = parser.parse_args()
    if args.op != "freeze" and json.loads(LOCK.read_bytes()) != freeze():
        raise ValueError("Transfer inputs changed")
    if args.op == "generate":
        generate(args.serving, args.root, args.previous)
    else:
        result = freeze() if args.op == "freeze" else score(args.root, json.loads(args.epochs.read_bytes()))
        sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
