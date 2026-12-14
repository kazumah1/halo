"""Sensitivity to an irrelevant study description. Synthetic requests only, no recordings at inference."""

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
    ministral_general,
    paired_context_fit,
    paired_grade,
    paired_score,
    paired_study,
    paired_tasks,
    program_run,
    program_score,
    task,
)

LOCK = Path(__file__).with_name("paired_context_lock.json")
VOICE = Path(__file__).with_name("paired_context_voice.json")


@lru_cache
def design():
    tasks = {}
    for i, row in enumerate(json.loads(VOICE.read_bytes())):
        spec = {k: v for k, v in row.items() if k not in ("question", "context")}
        a, b = spec["first"], spec["second"]
        for extra in (0, 1):
            question = (row["context"] + " " if extra else "") + row["question"]
            for order in (0, 1):
                prompt = paired_tasks.prompt(spec, question, [b, a] if order else [a, b]).replace(
                    "first condition summary minus second condition summary",
                    "the signed difference in the requested subtraction direction",
                )
                tasks[f"{i}-{extra}-{order}"] = spec, prompt
    if len(tasks) != 128:
        raise ValueError("Incomplete context study")
    return tasks


@lru_cache
def tables(i):
    spec = design()[f"{i}-0-0"][0]

    def block(j):
        return [
            (f"{j}-{p}", c, h, t, round(b * 10) / 8, round(r * 10) / 8, a)
            for p, c, h, t, b, r, a in epoch_tasks.rows(spec, 851300 + 5 * i + j)
        ]

    first = block(0)
    eligible = [p for p, x in epoch_tasks.reference(spec, first).items() if x is not None]
    return (
        first,
        block(1) + block(2),
        [r for r in first if r[0] not in eligible[1:]],
        [r for r in first if r[0] not in eligible],
    )


def requests(base=False):
    jobs = []
    if base:
        jobs.extend((k, b) for k, b in ministral_confirm.jobs({}, ministral_general.cases()) if k["arm"] == "base")
    template = paired_study.requests()[0][1]
    for rep, seed in enumerate(ministral_confirm.run.SEEDS, 1):
        for name, (_, text) in design().items():
            body = template | {"seed": seed, "messages": [{"role": "user", "content": text}]}
            jobs.append((program_run.key({"id": name}, "varied", rep, body) | {"group": "sql"}, body))
    return jobs


def freeze():
    return {
        "tasks": task.fingerprint(design()),
        "tables": task.fingerprint([tables(i) for i in range(32)]),
        "training": task.fingerprint(list(paired_context_fit.examples())),
        "requests": task.fingerprint(requests(True)),
    }


def generate(serving, answers, base):
    digest = json.loads((serving / "checkpoint.json").read_bytes())["adapter"]["adapter_model.safetensors"]
    ministral_confirm.generate(serving / "adapter", answers, requests=requests(base), retrained_sha256=digest)


@lru_cache(maxsize=2048)
def classify(i, sql):
    spec = design()[f"{i}-0-0"][0]
    for status, target in (("ok", spec), ("reverse", paired_tasks.opposite(spec))):
        if all(paired_grade.correct(sql, target, t) for t in tables(i)):
            return status
    return "miss"


def score(root):
    results = {}
    rates = {}
    probes = {c["id"]: c for c in ministral_general.cases()}
    general = defaultdict(Counter)
    for arm in ("balanced", "syntax", "context"):
        details = defaultdict(Counter)
        blocks = defaultdict(dict)
        path = root / f"{arm}.jsonl"
        for row in program_run.verify(path, requests(arm == "context")):
            if row["group"] == "general":
                c = probes[row["id"]]
                correct = row["finish"] == "stop" and ministral_general.grade(c, row["text"])
                general[c["category"]].update(correct=int(correct), total=1)
                continue
            i, extra, order = map(int, row["id"].split("-"))
            status = "length" if row["finish"] != "stop" else classify(i, program_score._strip(row["text"]))
            blocks[i, row["repetition"]][extra, order] = status
            details["with" if extra else "without"][status] += 1
        counts = [0] * 32
        for (i, seed), group in blocks.items():
            passed = int(len(group) == 4 and all(s == "ok" for s in group.values()))
            counts[i] += passed
            spec = design()[f"{i}-0-0"][0]
            for key in ("all", "person" if spec["report"] == "person" else "cohort", str(seed)):
                details[key].update(complete=passed, blocks=1)
            for order in (0, 1):
                details["transitions"][group[0, order] + "->" + group[1, order]] += 1
        with path.open("rb") as f:
            results[arm] = {"scores": details, "sha256": file_digest(f, "sha256").hexdigest()}
        rates[arm] = [v / 3 for v in counts]
    results["base_regression"] = general
    results["context_minus"] = {
        k: paired_score.paired_difference(rates["context"], rates[k]) for k in ("balanced", "syntax")
    }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("freeze", "generate", "score"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--serving", type=Path)
    parser.add_argument("--base", action="store_true")
    args = parser.parse_args()
    if args.op != "freeze" and freeze() != json.loads(LOCK.read_bytes()):
        raise ValueError("Context task changed")
    if args.op == "generate":
        generate(args.serving, args.answers, args.base)
    else:
        sys.stdout.write(
            json.dumps(freeze() if args.op == "freeze" else score(args.root), indent=2, sort_keys=True) + "\n"
        )
