"""Separate matched execution gains from gains where the base chose a wrong plan."""

import json
import sys
from pathlib import Path


def paired_counts(results):
    def by_key(model):
        rows = results[model + "_checklist"]["trials"]
        indexed = {(t["recording"], t["seed"]): t for t in rows}
        if len(indexed) != len(rows) or not indexed:
            raise ValueError("Expected distinct recording and seed pairs")
        return indexed

    base, candidate = by_key("base"), by_key("candidate")
    if base.keys() != candidate.keys():
        raise ValueError("Unmatched trials")
    gains = losses = plan_gains = 0
    for key, a in base.items():
        b = candidate[key]
        if a["relation"] != b["relation"]:
            raise ValueError("Pair type mismatch")
        if b["native"] and not a["verbatim_direct"]:
            gains += 1
            plan_gains += int(b["correct_plan_committed"] and not a["correct_plan_committed"])
        losses += int(a["verbatim_direct"] and not b["native"])
    return {"pairs": len(base), "gains": gains, "gains_with_plan_change": plan_gains, "losses": losses}


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        path = Path(filename)
        sys.stdout.write(f"{path.stem} {paired_counts(json.loads(path.read_bytes())['results'])}\n")
