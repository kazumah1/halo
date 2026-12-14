"""Measure changes caused by swapping the two condition names in a supplied inventory."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from projects.eeg.lab import epoch_inventory as inventory
from projects.eeg.lab import epoch_study as study
from projects.eeg.lab import epoch_tasks, program_run


def analyze(paths):
    pairs, _, _ = study.locked()
    arms = {}
    for desc, path in enumerate(paths):
        jobs = inventory.requests(descending=bool(desc))
        for answer, (_, prompt) in zip(program_run.verify(path, jobs), jobs, strict=True):
            i, j = map(int, answer["id"].split("-"))
            case = pairs[i][j]
            swapped = case | {"first": case["second"], "second": case["first"]}
            labels = sorted([case["first"], case["second"]], reverse=bool(desc))
            if not prompt["messages"][-1]["content"].endswith(study.task.encode(labels)):
                raise ValueError("Unexpected inventory order")
            match = "aligned" if labels[0] == case["first"] else "opposed"
            status = "other"
            if answer["finish"] == "stop":
                for label, spec in (("exact", case), ("reversed", swapped)):
                    if answer["text"] == epoch_tasks.gold(spec):
                        status = label
            row = arms.setdefault(answer["arm"], {}).setdefault(answer["id"], {})
            row[match] = status
            row["descending" if desc else "ascending"] = status
    result = {}
    for arm, records in arms.items():
        if len(records) != 64:
            raise ValueError("Incomplete inventory comparison")
        result[arm] = {
            key: Counter(r[key] for r in records.values()) for key in ("aligned", "opposed", "ascending", "descending")
        }
        result[arm]["aligned_to_opposed"] = Counter(r["aligned"] + " to " + r["opposed"] for r in records.values())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", type=Path, nargs=2, help="Ascending then descending JSONL")
    sys.stdout.write(json.dumps(analyze(parser.parse_args().answers), sort_keys=True, indent=2) + "\n")
