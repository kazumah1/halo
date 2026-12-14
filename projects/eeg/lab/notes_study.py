"""Independent writing styles with the same label inventory for every arm. Score only in offline Docker."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from projects.eeg.lab import (
    label_baseline,
    program_run,
    program_score,
    program_train,
    run,
    task,
)
from projects.eeg.lab import program_transfer as varied

FILES = ("field", "lab", "methods")
LOCK = varied.LOCK.with_name("notes-lock.json")
ARMS = ("base", "base_demo", "program", "varied")


def load(files=FILES):
    result = {}
    for author in files:
        pairs = {}
        source = Path(__file__).with_name(f"notes_{author}.json")
        for i, item in enumerate(json.loads(source.read_bytes(), object_pairs_hook=task.unique_object)):
            pair = f"{author}-{i:02d}"
            common = {k: item[k] for k in ("sites", "features", "conditions")}
            if any(len(set(v)) != n for v, n in zip(common.values(), (4, 3, 2), strict=True)):
                raise ValueError(pair)
            for v in common.values():
                if any(not re.fullmatch("[a-zA-Z0-9_.+ /()%-]+", label) for label in v):
                    raise ValueError(pair)
            a, b = (item[k] for k in ("a", "b"))
            changed = tuple(sorted(k for k in a if k != "question" and a[k] != b[k]))
            edit = program_score.EDITS[changed]
            entries = []
            for arm, c in enumerate((a, b)):
                if (
                    set(c) != {"question", "first", "second", "selected", "feature", "minimum", "margin"}
                    or {c["first"], c["second"]} != set(common["conditions"])
                    or c["feature"] not in common["features"]
                    or not set(c["selected"]) <= set(common["sites"])
                    or not 1 <= len(set(c["selected"])) == len(c["selected"]) <= 3
                    or c["minimum"] not in (8, 12, 16, 20, 24)
                    or not re.fullmatch(r"(?:0\.\d\d|1\.00)", c["margin"])
                    or Decimal(c["margin"]) < Decimal("0.10")
                ):
                    raise ValueError(pair)
                entries.append(common | c | {"pair": pair, "id": f"{pair}-{arm}"})
            pairs[pair] = (edit, *entries)
        if sorted(v[0] for v in pairs.values()) != sorted(list(program_score.EDITS.values()) * 4):
            raise ValueError(author)
        result.update(pairs)
    return result


def cases(pairs):
    return [c for _, a, b in pairs.values() for c in (a, b)]


def freeze(pairs):
    return {
        "questions": task.fingerprint(cases(pairs)),
        "prompts": task.fingerprint(
            [varied.chat(c, "dictionary", demo) for c in cases(pairs) for demo in [False, True]]
        ),
        "parser": sha256(Path(label_baseline.__file__).read_bytes()).hexdigest(),
        "seeds": list(run.SEEDS),
        "arms": list(ARMS),
        "sampling": run.SAMPLING | {"max_tokens": program_run.CAP},
    }


def jobs(pairs, first, second):
    if freeze(pairs) != json.loads(LOCK.read_bytes()) or first == second:
        raise ValueError("Different study or aliases")
    for case in cases(pairs):
        for rep, seed in enumerate(run.SEEDS, 1):
            for arm in ARMS:
                body = run.SAMPLING | {
                    "model": {"program": first, "varied": second}.get(arm, "eeg-base"),
                    "messages": varied.chat(case, "dictionary", arm == "base_demo"),
                    "max_tokens": program_run.CAP,
                    "seed": seed,
                }
                yield program_run.key(case, arm, rep, body), body


def scripted(c):
    inventory = {key: sorted(c[key]) for key in ("conditions", "features", "sites")}
    guess = label_baseline.predict(c["question"], inventory)
    return program_train.reference(guess) if guess else None


def score(pairs, rows):
    records = {arm: {i: {} for i in (1, 2, 3)} for arm in (*ARMS, "parser")}
    for row in rows:
        records[row["arm"]][row["repetition"]][row["id"]] = row
    for case in cases(pairs):
        text = scripted(case)
        for rep in records["parser"].values():
            rep[case["id"]] = {"text": text, "finish": "stop" if text else "abstain"}
    cache = {}

    def panel(group):
        result = {arm: program_score._arm(group, runs, True, cache) for arm, runs in records.items()}
        scores = {arm: data[1] for arm, data in result.items()}
        comparisons = program_score._comparisons(group, scores, "varied")
        for arm in ("program", "varied"):
            diff = program_score._comparisons(group, scores | {"base": scores["parser"]}, arm)
            comparisons[arm + "_minus_parser"] = diff[arm + "_minus_base"]
        return {"arms": {arm: data[0] for arm, data in result.items()}, "comparisons": comparisons}

    return {
        "overall": panel(pairs),
        "styles": {s: panel({k: v for k, v in pairs.items() if k.startswith(s + "-")}) for s in FILES},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["collect", "score"])
    parser.add_argument("program")
    parser.add_argument("varied")
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    args = parser.parse_args()
    table = load()
    requests = jobs(table, args.program, args.varied)
    if args.mode == "collect":
        headers = run.headers(args.url)
        with args.archive.open("x") as out, ThreadPoolExecutor(32) as pool:
            for record in pool.map(lambda job: run.generate(job, args.url, headers), requests):
                out.write(task.encode(record) + "\n")
    else:
        results = score(table, program_run.verify(args.archive, requests))
        with args.output.open("x") as out:
            json.dump(results, out, sort_keys=True, indent=2, allow_nan=False)
            out.write("\n")
