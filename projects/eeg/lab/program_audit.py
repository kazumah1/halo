"""Compare frozen EEG query splits and grade only the trusted SQL template."""

import argparse
import json
import re
from collections import Counter
from decimal import Decimal
from itertools import batched, combinations_with_replacement
from pathlib import Path
from random import Random

from projects.eeg.lab import program_external, program_grade, program_holdout, program_train, task

_LOCK = Path(__file__).resolve().parents[3] / "agent-docs/eeg/transfer-study/program-lock.json"


def _splits(root):
    supervised = list(program_train.examples())
    synthetic = list(program_holdout.cases())
    external = list(program_external.cases(root))
    prompts = [program_train.messages(c, demo) for c in synthetic + external for demo in (False, True)]
    hashes = {
        "training": task.fingerprint(supervised),
        "cases": task.fingerprint(synthetic),
        "external": task.fingerprint(external),
        "prompts": task.fingerprint(prompts),
    }
    lock = json.loads(_LOCK.read_text())
    if any(lock[name] != value for name, value in hashes.items()):
        raise ValueError("Program data or prompts differ from the frozen study")

    demo = program_train.build(Random(302), -1)
    splits = {"train": [], "validation": [], "demo": [demo], "synthetic": synthetic}
    for split, case, chat in supervised:
        if chat != program_train.messages(case) + [{"role": "assistant", "content": program_train.reference(case)}]:
            raise ValueError("Supervision differs from the question and trusted template")
        splits[split].append(case)
    for plain, shown in batched(prompts, 2):
        if shown != [
            plain[0],
            *program_train.messages(demo)[1:],
            {"role": "assistant", "content": program_train.reference(demo)},
            plain[1],
        ]:
            raise ValueError("Worked example changed")
    for case in external:
        splits.setdefault(case["id"].split("-")[1], []).append(case)
    return hashes, splits


def _tokens(text):
    return tuple(re.findall(r"[a-z]+[0-9]*|[0-9]+(?:\.[0-9]+)?", text.casefold()))


def _profile(case):
    words = _tokens(case["question"])
    sql = program_train.reference(case)
    masked = tuple("#" if any(c.isdigit() for c in w) else w for w in words)
    text = " ".join(masked)
    return {
        "id": case["id"],
        "exact": case["question"],
        "normalized": words,
        "masked": masked,
        "char5": {text[i : i + 5] for i in range(len(text) - 4)},
        "trigrams": {words[i : i + 3] for i in range(len(words) - 2)},
        "sql": sql,
        "sql_shape": re.sub(r"'[^']*'|\b\d+(?:\.\d+)?\b", "?", sql),
        "protocol": (
            case["first"],
            case["second"],
            tuple(sorted(case["selected"])),
            case["feature"],
            case["minimum"],
            Decimal(case["margin"]),
        ),
    }


def _similarity(left, right, key):
    same = left is right
    near = 0
    closest = -1
    ids = []
    for i, x in enumerate(left):
        a = x[key]
        for y in right[i + 1 :] if same else right:
            b = y[key]
            shared = len(a & b)
            size = len(a) + len(b) - shared
            if not size:
                raise ValueError("Question too short for Jaccard similarity")
            near += 5 * shared >= 4 * size
            score = shared / size
            if score > closest:
                closest, ids = score, [x["id"], y["id"]]
    return {"jaccard_ge_0.80": near, "max_jaccard": round(closest, 6), "closest_ids": ids}


def _overlap(left, right):
    same = left is right
    result = {}
    for key in ("exact", "normalized", "masked", "sql", "sql_shape", "protocol"):
        counts = Counter(row[key] for row in left)
        if same:
            result[key] = sum(n * (n - 1) // 2 for n in counts.values())
        else:
            result[key] = sum(counts[row[key]] for row in right)
    result["comparisons"] = len(left) * (len(left) - 1) // 2 if same else len(left) * len(right)
    for key in ("trigrams", "char5"):
        result[key] = _similarity(left, right, key)
    return result


def _control(cases, swapped=False):
    if swapped and any(a["pair"] != b["pair"] for a, b in batched(cases, 2)):
        raise ValueError("Opposite-arm control needs adjacent paired requests")
    counts = Counter()
    for i, case in enumerate(cases):
        sql = program_train.reference(cases[i ^ 1] if swapped else case)
        counterfactual = program_grade.grade(case, sql)
        counts["counterfactual_solve"] += counterfactual["solve"]
        solve = counterfactual["solve"]
        if "rows" in case:
            real = program_grade.grade_rows(case, sql, case["rows"])
            counts["real_solve"] += real["solve"]
            solve = solve and real["solve"]
        counts["solve"] += solve
    return dict(counts)


def audit(root: Path) -> dict:
    """Return input hashes, overlap counts, and trusted control outcomes, without loading responses."""
    hashes, splits = _splits(root)
    profiles = {name: [_profile(c) for c in cases] for name, cases in splits.items()}
    overlap = {
        f"{a}/{b}": _overlap(profiles[a], profiles[b])
        for a, b in combinations_with_replacement(splits, 2)
        if a != b or len(splits[a]) > 1
    }
    controls = {}
    for name, cases in splits.items():
        entry = {"requests": len(cases), "reference": _control(cases)}
        if name not in ("train", "validation", "demo"):
            entry["opposite"] = _control(cases, swapped=True)
        controls[name] = entry
    return {"hashes": hashes, "overlap": overlap, "controls": controls}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
