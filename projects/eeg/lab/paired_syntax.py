"""Fresh contrast wording after the list experiment. Score only inside offline isolation."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

from projects.eeg.lab import (
    epoch_tasks,
    ministral_general,
    paired_grade,
    paired_score,
    paired_study,
    paired_syntax_fit,
    paired_tasks,
    paired_transfer,
    program_run,
    program_score,
    task,
)
from projects.eeg.lab import ministral_confirm as confirm

LOCK = Path(__file__).with_name("paired_syntax_lock.json")
VOICE = Path(__file__).with_name("paired_syntax_voice.json")


@lru_cache
def design():
    cases = {}
    voice = json.loads(VOICE.read_bytes())
    if len(voice) != 32:
        raise ValueError("Expected 32 contrasts")
    for i, row in enumerate(voice):
        source = {k: v for k, v in row.items() if k not in ("question", "reverse")}
        names = [source["first"], source["second"]]
        cohort = paired_tasks.REPORTS[i % 4]
        for d, key in enumerate(("question", "reverse")):
            if any(row[key].count(n) != 1 for n in names) or row[key].index(names[0]) > row[key].index(names[1]):
                raise ValueError(f"Name order changed in {i} {key}")
            for report in ("person", cohort):
                spec = (paired_tasks.opposite(source) if d else source) | {"report": report}
                question = row[key]
                if report != "person":
                    question += " " + paired_transfer.QUESTIONS[report]
                for order in (0, 1):
                    text = paired_tasks.prompt(spec, question, names[::-1] if order else names).replace(
                        "first condition summary minus second condition summary",
                        "the signed difference in the requested subtraction direction",
                    )
                    cases[f"{i}-{report}-{d}-{order}"] = spec, text
    return cases


@lru_cache
def tables(i):
    spec = design()[f"{i}-person-0-0"][0]

    def one(j):
        return [
            (f"{j}-{p}", c, h, t, round(b * 10) / 8, round(r * 10) / 8, a)
            for p, c, h, t, b, r, a in epoch_tasks.rows(spec, 226000 + 5 * i + j)
        ]

    a = one(0)
    eligible = [p for p, x in epoch_tasks.reference(spec, a).items() if x is not None]
    return a, one(1) + one(2), [r for r in a if r[0] not in eligible[1:]], [r for r in a if r[0] not in eligible]


def requests():
    jobs = []
    for rep, seed in enumerate(confirm.run.SEEDS, 1):
        template = paired_study.requests()[0][1]
        for name, (_, text) in design().items():
            body = template | {"seed": seed, "messages": [{"role": "user", "content": text}]}
            jobs.append((program_run.key({"id": name}, "varied", rep, body) | {"group": "sql"}, body))
    return jobs


def freeze():
    return {
        "tasks": task.fingerprint(design()),
        "tables": task.fingerprint([tables(i) for i in range(32)]),
        "training": task.fingerprint(list(paired_syntax_fit.examples())),
        "requests": task.fingerprint(requests()),
        "general": task.fingerprint(paired_transfer.design()["general"]),
        "development": task.fingerprint(paired_study.requests()[:704]),
    }


def generate(serving, root, control):
    digest = json.loads((serving / "checkpoint.json").read_bytes())["adapter"]["adapter_model.safetensors"]
    jobs = {"balanced" if control else "syntax": requests()}
    if not control:
        jobs["development"] = paired_study.requests()[:704]
        jobs["regression"] = paired_transfer.design()["general"]
    for name, panel in jobs.items():
        confirm.generate(serving / "adapter", root / f"{name}.jsonl", requests=panel, retrained_sha256=digest)


@lru_cache(maxsize=2048)
def _grade(i, report, direction, sql):
    spec = design()[f"{i}-{report}-{direction}-0"][0]
    for status, target in (("ok", spec), ("reverse", paired_tasks.opposite(spec))):
        if all(paired_grade.correct(sql, target, t) for t in tables(i)):
            return status
    return "miss"


def score(root):
    results = {}
    paired = {}
    for arm in ("syntax", "balanced"):
        details = defaultdict(Counter)
        blocks = defaultdict(list)
        for row in program_run.verify(root / f"{arm}.jsonl", requests()):
            i, report, direction, order = row["id"].split("-")
            status = (
                "length"
                if row["finish"] != "stop"
                else _grade(int(i), report, direction, program_score._strip(row["text"]))
            )
            blocks[int(i), report, row["repetition"]].append(status)
            details["aligned" if direction == order else "opposed"][status] += 1
            details["forward" if direction == "0" else "backward"][status] += 1
        counts = [0] * 32
        for (i, report, seed), outcomes in blocks.items():
            passed = int(outcomes == ["ok"] * 4)
            counts[i] += passed
            keys = {report, "person" if report == "person" else "cohort", "all", str(seed)}
            # Secondary subset identified by a reader before reviewing inference.
            if i not in {1, 4, 7, 8, 11, 14, 23, 29, 30}:
                keys.add("sensitivity")
            for k in keys:
                details[k].update(outcomes)
                details[k].update(complete=passed, blocks=1)
        results[arm] = details
        paired[arm] = [n / 6 for n in counts]
    results["syntax_minus_balanced"] = paired_score.paired_difference(paired["syntax"], paired["balanced"])
    data = defaultdict(list)
    for row in program_run.verify(root / "development.jsonl", paired_study.requests()[:704]):
        i, r, d, _ = row["id"].split("-")
        data[row["id"]].append(
            "length"
            if row["finish"] != "stop"
            else paired_score.classify(int(i), r, d, program_score._strip(row["text"]))
        )
    results["development"] = paired_score._rates(data, 1)[0]
    results["development"]["away_from"] = Counter(
        statuses[0] for key, statuses in data.items() if int(key.split("-")[0]) in {5, 19, 24}
    )
    probes = {c["id"]: c for c in ministral_general.cases()}
    checks = defaultdict(Counter)
    for row in program_run.verify(root / "regression.jsonl", paired_transfer.design()["general"]):
        c = probes[row["id"]]
        correct = row["finish"] == "stop" and ministral_general.grade(c, row["text"])
        checks[c["category"]].update(correct=int(correct), total=1)
    results["regression"] = checks
    results["hashes"] = {}
    for name in ("balanced", "syntax", "development", "regression"):
        with (root / f"{name}.jsonl").open("rb") as stream:
            results["hashes"][name] = file_digest(stream, "sha256").hexdigest()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=["freeze", "generate", "score"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--serving", type=Path)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    if args.op != "freeze" and freeze() != json.loads(LOCK.read_bytes()):
        raise ValueError("Syntax panel changed")
    if args.op == "generate":
        generate(args.serving, args.root, args.control)
    else:
        sys.stdout.write(
            json.dumps(freeze() if args.op == "freeze" else score(args.root), indent=2, sort_keys=True) + "\n"
        )
