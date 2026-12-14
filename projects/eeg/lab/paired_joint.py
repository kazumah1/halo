"""Common test of subtraction and paired statistics. Score generated programs only in offline isolation."""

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

LOCK = Path(__file__).with_name("paired_joint_lock.json")
VOICE = Path(__file__).with_name("paired_joint_voice.json")
ARMS = ("previous", "bare", "balanced", "syntax", "context")


@lru_cache
def design():
    cases = {}
    for i, row in enumerate(json.loads(VOICE.read_bytes())):
        names = [row["first"], row["second"]]
        for direction, key in enumerate(("forward", "backward")):
            clause = row[key]
            if not all(clause.count(n) == 1 for n in names) or clause.index(names[0]) > clause.index(names[1]):
                raise ValueError(f"Order of mention changed at {i} {key}")
            for report in ("person", paired_tasks.REPORTS[i // 4 % 4]):
                spec = {
                    "first": names[direction],
                    "second": names[1 - direction],
                    "channel": ("F3", "Pz", "Oz", "C4", "Cz", "F4", "P3", "P4")[i % 8],
                    "minimum": 3 + i % 4,
                    "limit": 80 + i % 5 * 10,
                    "metric": "erp" if i % 2 else "power",
                    "summary": "mean" if i % 4 < 2 else "peak",
                    "report": report,
                }
                question = " ".join(
                    [
                        row["context"],
                        row["request"],
                        clause,
                        row["stat"] if report != "person" else "Report the difference for each person.",
                    ]
                )
                for order in (0, 1):
                    prompt = paired_tasks.prompt(spec, question, names[::-1] if order else names).replace(
                        "first condition summary minus second condition summary",
                        "the signed difference in the requested subtraction direction",
                    )
                    cases[f"{i}-{report}-{direction}-{order}"] = (spec, prompt)
    if len(cases) != 256:
        raise ValueError("Incomplete test panel")
    return cases


@lru_cache
def tables(i):
    spec = design()[f"{i}-person-0-0"][0]

    def block(j):
        return [
            (f"{j}-{p}", c, h, t, round(b * 10) / 8, round(r * 10) / 8, a)
            for p, c, h, t, b, r, a in epoch_tasks.rows(spec, 472100 + 5 * i + j)
        ]

    first = block(0)
    valid = [p for p, x in epoch_tasks.reference(spec, first).items() if x is not None]
    if len(valid) != 3:
        raise ValueError("Unexpected number of pairs")
    return (
        first,
        block(1) + block(2),
        [r for r in first if r[0] not in valid[1:]],
        [r for r in first if r[0] not in valid],
    )


def requests(base=False):
    template = paired_study.requests()[0][1]
    jobs = []
    for arm in ("base", "varied") if base else ("varied",):
        for rep, seed in enumerate(ministral_confirm.run.SEEDS, 1):
            for name, (_, text) in design().items():
                body = template | {"seed": seed, "messages": [{"role": "user", "content": text}]}
                jobs.append((program_run.key({"id": name}, arm, rep, body) | {"group": "sql"}, body))
    return jobs


def freeze():
    return {
        "tasks": task.fingerprint(design()),
        "tables": task.fingerprint([tables(i) for i in range(32)]),
        "requests": task.fingerprint(requests(True)),
    }


@lru_cache(maxsize=8192)
def classify(i, report, direction, sql):
    spec = design()[f"{i}-{report}-{direction}-0"][0]
    for status, target in (("ok", spec), ("reverse", paired_tasks.opposite(spec))):
        if all(paired_grade.correct(sql, target, t) for t in tables(i)):
            return status
    return "miss"


def score(root):
    blocks = defaultdict(dict)
    hashes = {}
    for arm in ARMS:
        path = root / f"{arm}.jsonl"
        with path.open("rb") as stream:
            hashes[arm] = file_digest(stream, "sha256").hexdigest()
        for row in program_run.verify(path, requests(arm == "previous")):
            i, report, d, o = row["id"].split("-")
            key = "base" if row["arm"] == "base" else arm
            blocks[key, int(i), row["repetition"]][report, d, o] = (
                "length" if row["finish"] != "stop" else classify(int(i), report, d, program_score._strip(row["text"]))
            )
    scores = defaultdict(lambda: defaultdict(Counter))
    by_case = defaultdict(lambda: [0] * 32)
    seeds_passed = {arm: [[] for _ in range(32)] for arm in ("base", *ARMS)}
    for (arm, i, rep), group in blocks.items():
        if len(group) != 8:
            raise ValueError("Incomplete block")
        details = scores[arm]
        success = int(all(s == "ok" for s in group.values()))
        by_case[arm][i] += success
        if success:
            seeds_passed[arm][i].append(1041 + rep)
        for key in ("all", str(1041 + rep)):
            details[key].update(complete=success, blocks=1)
            details[key].update(group.values())
        for report in ("person", paired_tasks.REPORTS[i // 4 % 4]):
            outcomes = [v for (r, _, _), v in group.items() if r == report]
            for key in {report, "person" if report == "person" else "cohort"}:
                details[key].update(outcomes)
                details[key].update(complete=int(outcomes == ["ok"] * 4), blocks=1)
            for d in ("0", "1"):
                details["aligned_to_opposed"][group[report, d, d] + "->" + group[report, d, str(1 - int(d))]] += 1
    rates = {k: [x / 3 for x in v] for k, v in by_case.items()}
    return {
        "scores": scores,
        "hashes": hashes,
        "per_scenario": by_case,
        "seeds_passed": seeds_passed,
        "context_minus": {
            k: paired_score.paired_difference(rates["context"], rates[k])
            for k in ("balanced", "syntax", "bare", "previous")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "score"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--serving", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if freeze() != json.loads(LOCK.read_bytes()):
        raise ValueError("Joint study changed")
    if args.action == "generate":
        digest = json.loads((args.serving / "checkpoint.json").read_bytes())["adapter"]["adapter_model.safetensors"]
        ministral_confirm.generate(
            args.serving / "adapter",
            args.root / f"{args.arm}.jsonl",
            requests=requests(args.arm == "previous"),
            retrained_sha256=digest,
        )
    else:
        sys.stdout.write(task.encode(score(args.root)) + "\n")
