"""Compare tabulated panels with the regenerated training and validation splits, without model outputs."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from projects.eeg.lab.panels import digest
from projects.eeg.lab.synthesis import examples
from projects.eeg.lab.task import COLUMNS, PLAN, messages

THRESHOLD = 0.8  # Same word-set screen as transfer_study/isolation.py.


def _keys(case):
    question = case["question"].casefold()
    words = frozenset(re.findall(r"[a-z0-9]+", question))
    rows = tuple(tuple(row[k] for k in COLUMNS) for row in case["rows"])
    if not words or not rows:
        raise ValueError("Missing request words or measurements")
    table = frozenset(Counter(rows).items())
    return {
        "id": case["id"],
        "input": messages(case)[1]["content"],
        "question": question,
        "table_ordered": rows,
        "table_unordered": table,
        "input_unordered": (question, table),
        "plan": tuple(tuple(sorted(case[k])) if k == "sites" else case[k] for k in PLAN),
        "words": words,
        "rows": frozenset(rows),
    }


def _jaccard(a, b):
    common = len(a & b)
    return common / (len(a) + len(b) - common)


def compare(cases, reference):
    """Count requests with any match in the entire reference split, regardless of task family."""
    if not cases or not reference:
        raise ValueError("Both the query and reference must contain cases")
    exact = {}
    for key in ("input", "question", "table_ordered", "table_unordered", "input_unordered", "plan"):
        index = {r[key] for r in reference}
        exact[key] = sum(c[key] in index for c in cases)
    near = {}
    for key in ("words", "rows"):
        hits = 0
        highest = -1
        for case in cases:
            score, best_id = max((_jaccard(case[key], r[key]), r["id"]) for r in reference)
            hits += score >= THRESHOLD
            if score > highest:
                highest = score
                nearest = [case["id"], best_id]
        near[key] = {"at_or_above": hits, "max": highest, "example_ids": nearest}
    return {"exact": exact, "jaccard": near}


def audit(root, *, source=examples):
    manifest = json.loads((root / "panels.json").read_bytes())
    splits = {"train": [], "validation": []}
    exports = {name: [] for name in splits}
    for name, case, chat in source():
        splits[name].append(_keys(case))
        exports[name].append({"id": case["id"], "messages": chat, "tools": []})

    results = {}
    for name, expected in manifest.items():
        if name in ("synthetic", "blind"):
            continue
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Invalid panel name")
        items = list(map(json.loads, (root / f"{name}.jsonl").read_bytes().splitlines()))
        if not items or expected != {"n": len(items), "sha256": digest(items)}:
            raise ValueError(f"Panel mismatch: {name}")
        families = {}
        for case in items:
            families.setdefault(case["family"], []).append(_keys(case))
        results[name] = {
            **expected,
            "families": {
                family: {
                    "requests": len(cases),
                    "distinct_tables": len({c["table_unordered"] for c in cases}),
                    **{split: compare(cases, bank) for split, bank in splits.items()},
                }
                for family, cases in families.items()
            },
        }
    if not results:
        raise ValueError("No tabulated panels")
    return {
        "regenerated_exports": {k: {"n": len(v), "sha256": digest(v)} for k, v in exports.items()},
        "threshold_inclusive": THRESHOLD,
        "method": (
            "Counts are per request with any match across all reference families. Input is the rendered user turn "
            "in table layout. Question and unordered input use case folding. Unordered tables preserve multiplicity. "
            "Plan ignores site order only. Jaccard uses question words [a-z0-9]+ or complete measurement rows "
            "as sets, omitting instructions, headers and row IDs. Example IDs give panel then reference. "
            "Templates and plans may recur without table reuse. This screen cannot assess pretraining exposure."
        ),
        "excluded_plan_controls": sorted(set(manifest) & {"synthetic", "blind"}),
        "development_validation_vs_train": compare(splits["validation"], splits["train"]),
        "panels": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panels_dir", type=Path)
    sys.stdout.write(
        json.dumps(audit(parser.parse_args().panels_dir), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
