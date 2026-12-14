"""Check for literal template filling and classify the two unified fits' errors without running SQL."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from projects.eeg.lab import paired_tasks, program_run, unified_controls, unified_panel


def audit(folder, requests):
    counts = Counter()
    phrases = Counter()
    groups = {i: n for n, group in enumerate(unified_panel.clusters(), start=1) for i in group}
    for row in program_run.verify(folder, requests):
        name = row["id"]
        i, _, d, _ = name.split("-")
        spec, _ = unified_panel.design()[name]
        text = row["text"]
        gold = paired_tasks.gold(spec)
        if row["finish"] != "stop":
            counts["truncated"] += 1
        elif text == gold:
            counts["literal"] += 1
        elif text == paired_tasks.gold(paired_tasks.opposite(spec)):
            counts["opposite_forward" if d == "0" else "opposite_backward"] += 1
            phrases[groups[int(i)]] += 1
        elif text.replace(" estimate'", "'") == gold:
            counts["label_suffix"] += 1
        else:
            counts["other"] += 1
    return {"strings": counts, "opposite_by_phrase": phrases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fresh", type=Path)
    parser.add_argument("controls", type=Path)
    args = parser.parse_args()
    report = {k: audit(args.fresh / f"{k}.jsonl", unified_panel.requests()) for k in unified_panel.ARMS}
    for arm in unified_controls.ARMS:
        report[arm] = audit(args.controls / f"{arm}.jsonl", unified_controls.requests(arm))
    sys.stdout.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
