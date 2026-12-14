"""Cohort queries over frozen visual, auditory and motor EEG measurement panels."""

import json
from collections import defaultdict
from collections.abc import Iterator
from hashlib import sha256
from itertools import batched
from pathlib import Path
from random import Random

_PANELS = (
    ("visual", "925d3ec2fbc417eb6ee5513739733b39d0f0d6dbbbbca7dbc94d6173a2c7e7b5"),
    ("auditory", "190c81e7ed8935e5095b097c6d610e497c866938daf4aac3d870b89051ed76da"),
    ("motor", "f1f81c4fc10860f6cd7362e779407c20e7dd4f63be18049f1c8638d936999813"),
)


def _read(path: Path, digest: str) -> list[dict]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    # Local JSONL copies can use different whitespace and escape conventions.
    encoded = "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in records)
    if sha256(encoded.encode()).hexdigest() != digest:
        raise ValueError(f"Unexpected {path.name} content. Restore the frozen EEG panel.")
    return records


def _table(panel: str, records: list[dict]) -> list[list]:
    rng = Random(f"external-{panel}")
    subjects = rng.sample(range(1, 25), 24)
    rows = []
    for subject, (a, b) in zip(subjects, batched(records, 2), strict=True):
        if a["rows"] != b["rows"]:
            raise ValueError("Expected identical measurements in the two arms for each subject")
        for c in a["rows"]:
            rows.append([f"S{subject:02d}", c["condition"], c["site"], c["feature"], c["n"], c["value"]])
    rng.shuffle(rows)
    return rows


def _pairs(panel: str, records: list[dict]) -> Iterator[tuple[dict, dict]]:
    if panel != "motor":
        yield from batched(records, 2)
        return

    # Each bilateral motor request occurs twice. Compare the two unilateral requests instead.
    groups = defaultdict(dict)
    for r in records:
        if len(r["sites"]) == 1:
            groups[r["first"], r["second"], r["feature"], r["minimum"], r["margin"]][r["sites"][0]] = r
    for by_site in groups.values():
        yield by_site["C3"], by_site["C4"]


def _question(panel: str, r: dict) -> str:
    first, second = r["first"], r["second"]
    measure, minimum, margin = r["feature"], r["minimum"], r["margin"]
    if panel == "visual":
        area = "Pz alone" if len(r["sites"]) == 1 else "the average of Cz and Pz"
        return (
            f"I need a participant report for the letter task. Use {area} in the {measure} window. "
            f"Take {second} as the baseline and report {first} minus that baseline. "
            f"Check for at least {minimum} accepted trials per condition at every electrode you use. "
            f"The tolerance is {margin} microvolts in either direction."
        )
    if panel == "auditory":
        area = "Fz" if len(r["sites"]) == 1 else "FC1 and FC2 with equal weights"
        return (
            f"Please rerun the tone analysis for everyone with a margin of {margin} microvolts. "
            f"Count a result as insufficient if either tone has fewer than {minimum} clean epochs "
            f"at any included lead. Use {area}. For the {measure} mean voltage, "
            f"subtract the {second} tone response from the {first} tone response."
        )
    return (
        f"For the hand imagery cohort, compare {measure} log power at {r['sites'][0]} only. "
        f"The contrast is {first} minus {second}, with a symmetric margin of {margin} dB. "
        f"Both hands need {minimum} or more usable trials each at that site. "
        f"Keep every participant in the report."
    )


def cases(root: Path) -> Iterator[dict]:
    """Yield 60 adjacent pairs with private cohort rows. Only question goes to the model."""
    for panel, digest in _PANELS:
        records = _read(Path(root) / f"{panel}.jsonl", digest)
        rows = _table(panel, records)
        conditions, sites, features = (sorted({row[col] for row in rows}) for col in (1, 2, 3))
        for index, protocols in enumerate(_pairs(panel, records), start=1):
            pair = f"external-{panel}-{index:02d}"
            for arm, r in enumerate(protocols):
                yield {
                    "id": f"{pair}-{arm}",
                    "pair": pair,
                    "question": _question(panel, r),
                    "conditions": conditions.copy(),
                    "sites": sites.copy(),
                    "features": features.copy(),
                    "first": r["first"],
                    "second": r["second"],
                    "selected": r["sites"].copy(),
                    "feature": r["feature"],
                    "minimum": r["minimum"],
                    "margin": str(r["margin"]),
                    "rows": [row.copy() for row in rows],
                }
