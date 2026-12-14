"""Common unseen requests for six adapters. Execute responses only in the offline Halo image."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

from projects.eeg.lab import (
    epoch_tasks,
    ministral_confirm,
    paired_grade,
    paired_score,
    paired_study,
    paired_tasks,
    program_run,
    program_score,
    task,
)

ARMS = ("balanced", "bare", "syntax", "context", "train42", "train73")
VOICE = Path(__file__).with_name("unified_voice.json")
LOCK = Path(__file__).with_name("unified_panel_lock.json")
STAT = ("positive", "se", "variance", "interval")


@lru_cache
def design():
    prompts = {}
    for i, r in enumerate(json.loads(VOICE.read_bytes())):
        j = (13 * i + 5) % 48
        names = [r["first"], r["second"]]
        op = j // 4 % 4
        for direction, key in enumerate(("forward", "backward")):
            clause = r[key]
            if any(clause.count(n) != 1 for n in names) or clause.index(names[0]) >= clause.index(names[1]):
                raise ValueError("Unexpected mention order")
            for report in ("person", STAT[j % 4]):
                spec = {
                    "first": names[direction],
                    "second": names[1 - direction],
                    "channel": ("P4", "C3", "Oz", "PO8", "Fz", "F3", "C4", "CPz")[j % 8],
                    "limit": 57 + j,
                    "minimum": 3 + j % 6,
                    "report": report,
                    "metric": "power" if op in (1, 3) else "erp",
                    "summary": "peak" if op in (1, 2) else "mean",
                }
                q = " ".join(
                    [
                        r["context"],
                        r["request"],
                        clause,
                        "Give the difference for each person." if report == "person" else r["stat"],
                    ]
                )
                for order, labels in enumerate((names, names[::-1], [])):
                    text = paired_tasks.prompt(spec, q, labels).replace(
                        "first condition summary minus second condition summary",
                        "the signed difference in the requested subtraction direction",
                    )
                    prompts[f"{i}-{report}-{direction}-{order}"] = spec, text
    if len(prompts) != 576:
        raise ValueError("Incomplete panel")
    return prompts


@lru_cache
def tables(i):
    spec = design()[f"{i}-person-0-0"][0]

    def block(j):
        return [
            (f"{j}-{p}", c, h, t, round(b * 10) / 8, round(r * 10) / 8, a)
            for p, c, h, t, b, r, a in epoch_tasks.rows(spec, 1987100 + 5 * i + j)
        ]

    first = block(0)
    eligible = [p for p, x in epoch_tasks.reference(spec, first).items() if x is not None]
    if len(eligible) != 3:
        raise ValueError("Bad support")
    return (
        first,
        block(1) + block(2),
        [r for r in first if r[0] not in eligible[1:]],
        [r for r in first if r[0] not in eligible],
    )


def requests():
    jobs = []
    template = paired_study.requests()[0][1]
    for rep, seed in enumerate(ministral_confirm.run.SEEDS, 1):
        for name, (_, text) in design().items():
            body = template | {"seed": seed, "messages": [{"role": "user", "content": text}]}
            jobs.append((program_run.key({"id": name}, "varied", rep, body) | {"group": "sql"}, body))
    return jobs


def freeze():
    return {
        "prompts": task.fingerprint(design()),
        "tables": task.fingerprint([tables(i) for i in range(48)]),
        "requests": task.fingerprint(requests()),
    }


def clusters():
    groups = defaultdict(list)
    for i, r in enumerate(json.loads(VOICE.read_bytes())):
        phrases = tuple(r[k].replace(r["first"], "A").replace(r["second"], "B") for k in ("forward", "backward"))
        groups[phrases].append(i)
    if len(groups) != 16 or any(len(g) != 3 for g in groups.values()):
        raise ValueError("Expected 16 phrase pairs")
    return list(groups.values())


@lru_cache(maxsize=16384)
def grade(i, report, d, sql):
    spec = design()[f"{i}-{report}-{d}-0"][0]
    for label, target in (("ok", spec), ("reverse", paired_tasks.opposite(spec))):
        if all(paired_grade.correct(sql, target, rows) for rows in tables(i)):
            return label
    return "miss"


def score(path, *, expected=None):
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    groups = defaultdict(dict)
    counts = defaultdict(Counter)
    for row in program_run.verify(path, requests() if expected is None else expected):
        i, r, d, o = row["id"].split("-")
        status = grade(int(i), r, d, program_score._strip(row["text"])) if row["finish"] == "stop" else "length"
        groups[int(i), row["repetition"]][r, d, o] = status
        counts["plain" if o == "2" else "aligned" if d == o else "opposed"][status] += 1
    wins = [0] * 48
    passes = []
    for (i, rep), group in groups.items():
        if len(group) != 12:
            raise ValueError("Incomplete answers")
        cohort = next(r for r, _, _ in group if r != "person")
        for report in ("person", cohort):
            for d in ("0", "1"):
                counts["switches"][group[report, d, d] + "->" + group[report, d, str(1 - int(d))]] += 1
        selections = {
            "all": list(group.values()),
            "no_list": [s for (_, _, o), s in group.items() if o == "2"],
            "listed": [s for (_, _, o), s in group.items() if o != "2"],
            "person": [s for (r, _, _), s in group.items() if r == "person"],
            "cohort": [s for (r, _, _), s in group.items() if r != "person"],
        }
        selections[cohort] = selections["cohort"]
        selections[str(1041 + rep)] = selections["all"]
        for k, vals in selections.items():
            counts[k].update(vals)
            counts[k].update(complete=int(all(s == "ok" for s in vals)), blocks=1)
        if all(s == "ok" for s in group.values()):
            wins[i] += 1
            passes.append([i, 1041 + rep])
    return {"sha256": digest, "scores": counts, "per_scenario": wins, "passes": passes}


def compare(root):
    results = {arm: score(root / (arm + ".jsonl")) for arm in ARMS}
    rates = {arm: [sum(v["per_scenario"][i] for i in g) / 9 for g in clusters()] for arm, v in results.items()}
    return {
        "arms": results,
        "phrases": clusters(),
        "contrasts": {k: {a: paired_score.paired_difference(rates[k], rates[a]) for a in ARMS[:4]} for k in ARMS[4:]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "score"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--serving", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if freeze() != json.loads(LOCK.read_bytes()):
        raise ValueError("Panel changed")
    if args.action == "generate":
        sha = json.loads((args.serving / "checkpoint.json").read_bytes())["adapter"]["adapter_model.safetensors"]
        ministral_confirm.generate(
            args.serving / "adapter", args.root / f"{args.arm}.jsonl", requests=requests(), retrained_sha256=sha
        )
    else:
        sys.stdout.write(task.encode(compare(args.root)) + "\n")
