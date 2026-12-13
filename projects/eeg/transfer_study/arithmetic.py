"""Post hoc free-format scoring on a separate repeat of the synthetic tasks."""

import json
import re
import sys
from hashlib import sha256
from pathlib import Path


def interpret(last):
    match = re.fullmatch(r"(?:(?:Final answer|Answer): )?(?:([0-9]+)|\*\*([0-9]+)\*\*)", last)
    return (match[1] or match[2]) if match else None


def audit(records, outputs):
    mapping = {}
    for line in outputs:
        r = json.loads(line)
        choice = r["choice"]
        text = choice["message"]["content"].strip()
        key = sha256(json.dumps(choice, sort_keys=True).encode()).hexdigest()
        mapping[key] = (r["expected"], text.splitlines()[-1])
    result = []
    for row in records:
        if row["kind"] != "arithmetic":
            continue
        for model, outcome in row["outcomes"].items():
            expected, last = mapping[outcome["sha256"]]
            result.append(
                {
                    "id": row["id"],
                    "model": model,
                    "sha256": outcome["sha256"],
                    "expected": expected,
                    "last": last,
                    "correct": interpret(last) == expected,
                }
            )
    if len(result) != 72:
        raise ValueError("Expected 24 calculations for each of three models")
    return result


if __name__ == "__main__":
    records = json.loads(Path(sys.argv[1]).read_text())["records"]
    final = audit(records, Path(sys.argv[2]).read_text().splitlines())
    sys.stdout.write(json.dumps(final, indent=2) + "\n")
