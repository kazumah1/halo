"""Descriptive overlap of complete blocks, matched on scenario and decoding seed."""

import argparse
import json
import sys
from pathlib import Path

from projects.eeg.lab.unified_panel import ARMS


def compare(scores):
    controls = ARMS[:4]
    blocks = {(i, seed) for i in range(48) for seed in range(1042, 1045)}
    passes = {}
    for name in ARMS:
        arm = scores["arms"][name]
        passed = {tuple(pair) for pair in arm["passes"]}
        if (
            not passed <= blocks
            or len(passed) != len(arm["passes"])
            or len(passed) != arm["scores"]["all"]["complete"]
            or [sum(j == i for j, _ in passed) for i in range(48)] != arm["per_scenario"]
        ):
            raise ValueError("Inconsistent complete blocks")
        passes[name] = passed
    groups = {k: passes[k] for k in controls}
    groups["any_prior"] = set.union(*groups.values())
    groups["every_prior"] = set.intersection(*(passes[k] for k in controls))
    result = {}
    for name in ARMS[4:]:
        new = passes[name]
        comparison = {}
        for k, old in groups.items():
            comparison[k] = {
                "retained": len(old & new),
                "lost": len(old - new),
                "gained": len(new - old),
                "neither": len(blocks - (old | new)),
            }
        result[name] = {
            "comparison": comparison,
            "without_scenario_39": sum(i != 38 for i, _ in new),
            "new_blocks": sorted(new - groups["any_prior"]),
            "lost_blocks": sorted(groups["any_prior"] - new),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(compare(json.loads(args.report.read_bytes())["fresh"]), indent=2) + "\n")
