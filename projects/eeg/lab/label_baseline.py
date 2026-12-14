"""Post-hoc literal-label parser. Recover requested slots only, with no SQL or model calls."""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from projects.eeg.lab import program_transfer, task


def predict(question, inventory):
    """Consume only the request and all permissible labels, including distractors."""
    labels = {}
    for field, choices in inventory.items():
        for choice in choices:
            key = choice.lower()
            if key in labels:
                return None
            labels[key] = field, choice
    names = "|".join(map(re.escape, sorted(labels, key=len, reverse=True)))
    slots = defaultdict(list)

    def replace(match):
        field, label = labels[match.group()]
        if label not in slots[field]:
            slots[field].append(label)
        return " CONDITION " if field == "conditions" else " "

    masked = re.sub(rf"(?<![\w-])(?:{names})(?![\w-])", replace, question.lower())
    numbers = re.findall(r"(?<![\w.])\d+(?:\.\d+)?\b", masked)
    counts = [s for s in numbers if "." not in s]
    margins = [s for s in numbers if "." in s]
    if not slots["sites"] or list(map(len, (slots["conditions"], slots["features"], counts, margins))) != [2, 1, 1, 1]:
        return None

    first, second = slots["conditions"]
    # Assume mention order except for reference-first and reversed subtraction.
    if re.search(
        r"\bsubtract\s+CONDITION\b[^.?!]*?\bfrom\b|"
        r"\bfrom\s+CONDITION\s+to\s+CONDITION\b|"
        r"\bCONDITION\s+as\s+(?:the\s+)?(?:baseline|reference)\b",
        masked,
    ):
        first, second = second, first
    return {
        "first": first,
        "second": second,
        "selected": sorted(slots["sites"]),
        "feature": slots["features"][0],
        "minimum": int(counts[0]),
        "margin": Decimal(margins[0]),
    }


def summarize(cases):
    by_panel = defaultdict(Counter)
    pairs = defaultdict(list)
    failures = {}
    for case in cases:
        panel = case["pair"].split("-")[1] if case["pair"].startswith("external-") else "named"
        inventory = {field: sorted(case[field]) for field in ("conditions", "features", "sites")}
        guess = predict(case["question"], inventory)
        expected = {
            **{field: case[field] for field in ("first", "second", "feature", "minimum")},
            "selected": sorted(case["selected"]),
            "margin": Decimal(str(case["margin"])),
        }
        errors = ["abstained"] if guess is None else [k for k in expected if guess[k] != expected[k]]
        if errors:
            failures[case["id"]] = errors
        by_panel[panel].update(requests=1, parsed=int(guess is not None), exact=int(not errors))
        pairs[panel, case["pair"]].append(not errors)
    for (panel, _), outcomes in pairs.items():
        if len(outcomes) != 2:
            raise ValueError("Expected paired requests")
        by_panel[panel].update(pairs=1, complete=int(all(outcomes)))
    return {"panels": dict(by_panel), "failures": failures}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cases = program_transfer.design(args.root, program_transfer.SEED)
    digest = task.fingerprint(cases)
    if digest != json.loads(program_transfer.LOCK.read_bytes())["cases"]:
        raise ValueError("Expected the frozen follow-up")
    report = summarize(cases)
    report["design_sha256"] = digest
    report["source_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    sys.stdout.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
