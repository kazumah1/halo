"""Prospective post-SFT sensitivity study. Execute generated queries only in offline Docker."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from projects.eeg.lab import ministral_confirm as c
from projects.eeg.lab import (
    ministral_general,
    notes_study,
    program_audit,
    program_run,
    program_score,
    program_train,
    program_varied,
    task,
)

LOCK = c.LOCK.with_name("preference-lock.json")
ARMS = ("base", "varied", "half", "dpo")


def preferences():
    # Only SFT training demonstrations. No scoring prompts or observed completions.
    for i, (split, row, chat) in enumerate(program_varied.examples()):
        if i == 192:
            break
        if split != "train":
            raise ValueError("Unexpected training split")
        other = dict(row)
        kind = ("direction", "site", "measure", "count")[i % 4]
        if kind == "direction":
            other.update(first=row["second"], second=row["first"])
        elif kind == "site":
            replacement = next(site for site in row["sites"] if site not in row["selected"])
            other["selected"] = [replacement, *row["selected"][1:]]
        elif kind == "measure":
            other["feature"] = next(f for f in row["features"] if f != row["feature"])
        else:
            other["minimum"] = 12 if row["minimum"] == 8 else 8
        chosen = chat[-1]["content"]
        rejected = program_train.reference(other)
        if chosen == rejected:
            raise ValueError("Ineffective edit")
        yield {"id": row["id"], "kind": kind, "prompt": chat[:-1], "chosen": chosen, "rejected": rejected}


def design():
    pairs = notes_study.load(("independent", "heldwriter"))
    probes = json.loads(Path(__file__).with_name("retention.json").read_bytes())
    if len({r["user"] for r in probes}) != 64 or len({r["id"] for r in probes}) != 64:
        raise ValueError("Duplicate probe")
    for r in probes:
        r["target"] = r["answer"]
        r["messages"] = [
            {"role": "system", "content": ministral_general._SYSTEM},
            {"role": "user", "content": r["user"]},
        ]
    return pairs, probes


def requests():
    return [(key, b) for key, b in c.jobs(*design()) if key["arm"] != "base_demo"]


def freeze():
    return {
        "pairs": task.fingerprint(design()),
        "requests": task.fingerprint(requests()),
        "training": task.fingerprint(list(preferences())),
        "adapter": c.WEIGHTS,
        "config": c.CONFIG,
        "parser": notes_study.freeze(design()[0])["parser"],
    }


def audit():
    pairs, _ = design()
    cases = notes_study.cases(pairs)
    earlier = [row for _, row, _ in program_varied.examples()]
    tests = notes_study.cases(notes_study.load((*notes_study.FILES, *c.AUTHORS)))
    profiles = list(map(program_audit._profile, cases))
    return {
        "training_and_validation": program_audit._overlap(list(map(program_audit._profile, earlier)), profiles),
        "earlier_notes": program_audit._overlap(list(map(program_audit._profile, tests)), profiles),
        "reference": program_audit._control(cases),
        "swapped": program_audit._control(cases, swapped=True),
    }


def score(root):
    pairs, probes = design()
    index = {p["id"]: p for p in probes}
    checks = {arm: {p["category"]: Counter() for p in probes} for arm in ARMS}
    records = {arm: {r: {} for r in (1, 2, 3)} for arm in (*ARMS, "parser")}
    for method in ("sft", "half", "dpo"):
        expected = [item for item in requests() if method == "sft" or item[0]["arm"] == "varied"]
        for row in program_run.verify(root / (method + ".jsonl"), expected):
            arm = row["arm"] if method == "sft" else method
            if row["group"] == "general":
                probe = index[row["id"]]
                checks[arm][probe["category"]].update(
                    total=1, correct=ministral_general.grade(probe, row["text"]), truncated=row["finish"] == "length"
                )
            else:
                records[arm][row["repetition"]][row["id"]] = row
    for case in notes_study.cases(pairs):
        text = notes_study.scripted(case)
        for rep in records["parser"].values():
            rep[case["id"]] = {"text": text, "finish": "stop" if text else "abstain"}
    cache = {}
    result = {arm: program_score._arm(pairs, reps, True, cache) for arm, reps in records.items()}
    fractions = {key: data[1] for key, data in result.items()}
    contrasts = {
        arm: program_score._comparisons(
            pairs, {"base": fractions["varied"], "base_demo": fractions["varied"], "program": fractions[arm]}
        )["program_minus_base"]
        for arm in ("half", "dpo", "base", "parser")
    }
    return {
        "arms": {arm: data[0] for arm, data in result.items()},
        "general": checks,
        "against_sft": contrasts,
        "by_writer": {
            author: {
                arm: program_score._arm(
                    {k: v for k, v in pairs.items() if k.startswith(author + "-")}, reps, True, cache
                )[0]["complete"]
                for arm, reps in records.items()
            }
            for author in ("independent", "heldwriter")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["audit", "score", "export"])
    parser.add_argument("path", type=Path, nargs="?")
    args = parser.parse_args()
    if freeze() != json.loads(LOCK.read_bytes()):
        raise ValueError("Preference study drift")
    if args.mode == "export":
        for row in preferences():
            sys.stdout.write(task.encode(row) + "\n")
    else:
        sys.stdout.write(
            json.dumps(audit() if args.mode == "audit" else score(args.path), indent=2, sort_keys=True) + "\n"
        )
