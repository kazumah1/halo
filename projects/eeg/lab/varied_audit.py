"""Audit the two locked query datasets with trusted template controls. No model responses are read."""

import argparse
import json
from collections import Counter
from decimal import Decimal
from itertools import batched, combinations_with_replacement
from pathlib import Path

from projects.eeg.lab import program_audit, program_train, program_transfer, program_varied, task

_LABELS = ("conditions", "sites", "features")
_SUPERVISED = ("original_train", "original_validation", "varied_train", "varied_validation", "demo")


def _inventory(cases):
    """Require a complete identical inventory within each pair and unchanged plain and example messages."""
    inventories = Counter()
    for left, right in batched(cases, 2):
        catalog = {k: sorted(left[k]) for k in _LABELS}
        if left["pair"] != right["pair"] or catalog != {k: sorted(right[k]) for k in _LABELS}:
            raise ValueError("Pair or label inventory changed")
        if any(len(set(v)) != len(v) for v in catalog.values()):
            raise ValueError("Duplicate stored label")
        encoded = task.encode(catalog)
        for c in (left, right):
            if (
                sorted([c["first"], c["second"]]) != catalog["conditions"]
                or not set(c["selected"]) <= set(catalog["sites"])
                or c["feature"] not in catalog["features"]
            ):
                raise ValueError("Requested label absent from inventory")
            if "rows" in c and any(
                sorted({row[i] for row in c["rows"]}) != catalog[k] for i, k in enumerate(_LABELS, start=1)
            ):
                raise ValueError("Inventory differs from recorded labels")
            for demo in (False, True):
                plain = program_train.messages(c, demo)
                if program_transfer.chat(c, "plain", demo) != plain:
                    raise ValueError("Plain prompt changed")
                plain[-1]["content"] += "\nAll stored labels in this table: " + encoded
                if program_transfer.chat(c, "dictionary", demo) != plain:
                    raise ValueError("Inventory prompt differs from complete label list")
        inventories[encoded] += 1
    return {"pairs": sum(inventories.values()), "distinct_inventories": len(inventories)}


def _slots(cases):
    """Keep requested values only. Site order is irrelevant under equal weights."""
    return {
        "ordered_conditions": [(c["first"], c["second"]) for c in cases],
        "channel_set": [tuple(sorted(c["selected"])) for c in cases],
        "feature": [c["feature"] for c in cases],
        "minimum": [c["minimum"] for c in cases],
        "margin": [Decimal(c["margin"]) for c in cases],
    }


def _coverage(source, cases):
    result = {}
    for key, values in _slots(cases).items():
        shared = set(values).intersection(source[key])
        result[key] = {
            "distinct": len(set(values)),
            "distinct_seen": len(shared),
            "requests_seen": sum(v in shared for v in values),
        }
    return result


def _inputs(root):
    original, first = program_audit._splits(root)
    lock = program_transfer.lock(root)
    if lock != json.loads(program_transfer.LOCK.read_bytes()):
        raise ValueError("Follow-up lock mismatch")
    cases = program_transfer.design(root, lock["seed"])
    if cases[96:] != first["visual"] + first["auditory"] + first["motor"]:
        raise ValueError("Recorded panels differ from the first study")
    splits = {
        "original_train": first["train"],
        "original_validation": first["validation"],
        "varied_train": [],
        "varied_validation": [],
        "demo": first["demo"],
        "original_synthetic": first["synthetic"],
        "named": cases[:96],
        **{k: first[k] for k in ("visual", "auditory", "motor")},
    }
    for split, c, chat in program_varied.examples():
        if chat != program_train.messages(c) + [{"role": "assistant", "content": program_train.reference(c)}]:
            raise ValueError("Supervision differs from trusted template")
        splits["varied_" + split].append(c)
    return {"original": original, "varied": lock}, splits


def audit(root: Path) -> dict:
    """Compare requests, SQL, and protocol overlap and test both members of each pair."""
    hashes, splits = _inputs(root)
    profiles = {k: [program_audit._profile(c) for c in cases] for k, cases in splits.items()}
    controls = {}
    for name, cases in splits.items():
        entry = {
            "requests": len(cases),
            "distinct_queries": len({p["sql"] for p in profiles[name]}),
            "distinct_protocols": len({p["protocol"] for p in profiles[name]}),
            "reference": program_audit._control(cases),
        }
        if name not in _SUPERVISED:
            entry["opposite"] = program_audit._control(cases, swapped=True)
            if name != "original_synthetic":
                entry["inventory"] = _inventory(cases)
        controls[name] = entry
    overlap = {
        f"{a}/{b}": program_audit._overlap(profiles[a], profiles[b])
        for a, b in combinations_with_replacement(splits, 2)
        if a != b or len(splits[a]) > 1
    }
    coverage = {}
    for name in ("original_train", "varied_train"):
        slots = _slots(splits[name])
        coverage[name] = {k: _coverage(slots, splits[k]) for k in ("named", "visual", "auditory", "motor")}
    return {"hashes": hashes, "controls": controls, "overlap": overlap, "slot_coverage": coverage}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
