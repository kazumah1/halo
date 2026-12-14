"""Offline only. Execute each distinct response on all four hidden tables."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from random import Random
from statistics import mean

from projects.eeg.lab import paired_grade, paired_tasks, program_run, program_score, run
from projects.eeg.lab import paired_study as study


@lru_cache(maxsize=8192)
def classify(index, report, direction, sql):
    # The table and target are identical for aligned, opposed and missing lists.
    name = f"{index}-{report}-{direction}-aligned"
    spec = study.design()[name][0]
    data = study.tables(index)
    if all(paired_grade.correct(sql, spec, rows) for rows in data):
        return "ok"
    if all(paired_grade.correct(sql, paired_tasks.opposite(spec), rows) for rows in data):
        return "reverse"
    return "miss"


def grade(path, previous=False):
    study.locked()
    jobs = study.requests()
    if previous:
        jobs = study.requests("base")[:704] + jobs
    outcomes = defaultdict(lambda: defaultdict(list))
    for row in program_run.verify(path, jobs):
        name = row["id"]
        index, report, direction, _ = name.split("-")
        history = outcomes[row["arm"]][name]
        if (
            row["repetition"] != 1 + len(history)
            or row["finish"] not in ("stop", "length")
            or not isinstance(row["text"], str)
        ):
            raise ValueError("Unexpected generation")
        sql = program_score._strip(row["text"])
        history.append("length" if row["finish"] == "length" else classify(int(index), report, direction, sql))
    with path.open("rb") as f:
        return {"sha256": file_digest(f, "sha256").hexdigest(), "outcomes": outcomes}


def _rates(data, repeats):
    counts = defaultdict(Counter)
    scenarios = defaultdict(lambda: [0] * 32)
    if data.keys() != study.design().keys() or any(len(x) != repeats for x in data.values()):
        raise ValueError("Incomplete panel")
    for i in range(32):
        for seed in range(repeats):
            for report in ("person", *paired_tasks.REPORTS):
                spec = study.design()[f"{i}-{report}-0-aligned"][0]
                kind = "person" if report == "person" else "cohort"
                held = spec["summary"] == "peak" and (spec["metric"] == "power" or report == "interval")
                split = kind + ("_new" if held else "_seen")
                keys = {kind, split, report, f"{kind}_seed_{run.SEEDS[seed]}"}
                outcomes = []
                for direction in (0, 1):
                    prefix = f"{i}-{report}-{direction}-"
                    if report == "person":
                        status = data[prefix + "bare"][seed]
                        counts["without_list"][status] += 1
                        counts["without_list"]["requests"] += 1
                    aligned, opposed = (data[prefix + key][seed] for key in ("aligned", "opposed"))
                    outcomes.extend([aligned, opposed])
                    for order, value in [("aligned", aligned), ("opposed", opposed)]:
                        counts[kind + "_" + order][value] += 1
                        counts[kind + "_" + order]["requests"] += 1
                    counts[kind + "_switches"][aligned + "->" + opposed] += 1
                passed = all(x == "ok" for x in outcomes)
                for key in keys:
                    counts[key].update(outcomes)
                    counts[key].update(requests=4, complete=int(passed), blocks=1)
                scenarios[kind][i] += int(passed)
    rates = {key: [x / (repeats * (1 if key == "person" else 4)) for x in values] for key, values in scenarios.items()}
    return dict(counts), rates


def paired_difference(left, right):
    delta = [x - y for x, y in zip(left, right, strict=True)]
    rng = Random(68154)
    draws = sorted(sum(rng.choices(delta, k=len(delta))) / len(delta) for _ in range(10000))
    return {
        "difference": mean(delta),
        "interval": [draws[249], draws[9749]],
        "better": sum(x > 0 for x in delta),
        "worse": sum(x < 0 for x in delta),
        "tied": sum(x == 0 for x in delta),
    }


def summarize(reports):
    details = {}
    rates = {}
    for name, report in reports.items():
        for arm, results in report["outcomes"].items():
            tag = "untuned" if arm == "base" else name
            details[tag], rates[tag] = _rates(results, 1 if arm == "base" else 3)
    comparison = {}
    for control in ("previous", "bare"):
        comparison[control] = {
            k: paired_difference(rates["balanced"][k], rates[control][k]) for k in ("person", "cohort")
        }
    return {
        "scores": details,
        "balanced_minus": comparison,
        "source": {name: report["sha256"] for name, report in reports.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--previous", action="store_true")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        out = summarize(
            {k: json.loads((args.path / f"{k}.json").read_bytes()) for k in ("previous", "bare", "balanced")}
        )
    else:
        out = grade(args.path, args.previous)
    sys.stdout.write(json.dumps(out, sort_keys=True, indent=2) + "\n")
