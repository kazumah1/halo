"""Trial-level transfer. Run audit and scoring only inside a resource-limited offline container."""

import argparse
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from hashlib import file_digest
from itertools import count
from math import isfinite
from pathlib import Path

from projects.eeg.lab import epoch_tasks as trial
from projects.eeg.lab import ministral_confirm as confirm
from projects.eeg.lab import program_grade, program_run, program_score, task

VOICE = Path(__file__).with_name("epoch_voice.json")
LOCK = confirm.LOCK.with_name("epoch-lock.json")


def design():
    pairs = json.loads(VOICE.read_bytes())
    train = list(trial.examples())
    demos = {}
    for split, spec, chat in train:
        if split == "train":
            demos.setdefault((spec["metric"], spec["summary"]), chat)
    if set(demos) != {("erp", "mean"), ("erp", "peak"), ("power", "mean")} or len(pairs) != 32:
        raise ValueError("Expected three training algorithms and 32 pairs")
    requests = []
    for arm in confirm.model.ARMS:
        for i, pair in enumerate(pairs):
            if len(pair) != 2:
                raise ValueError("Incomplete pair")
            for j, case in enumerate(pair):
                messages = [turn for chat in demos.values() for turn in chat] if arm == "base_demo" else []
                messages.append({"role": "user", "content": trial.prompt(case, case["question"])})
                body = {
                    "messages": messages,
                    "model": confirm.model.MODEL,
                    "revision": confirm.model.REVISION,
                    "max_new_tokens": 768,
                    "seed": 1042,
                    "temperature": 0.2,
                    "top_k": 0,
                    "top_p": 1.0,
                    "do_sample": True,
                }
                requests.append((program_run.key({"id": f"{i}-{j}"}, arm, 1, body) | {"group": "sql"}, body))
    return pairs, train, requests


def tables(i, pair):
    channels = [pair[0]["channel"], pair[1]["channel"], "Extra"]
    return [trial.rows(spec, 6000 + 2 * i + j, channels=channels) for j, spec in enumerate(pair)]


def freeze():
    pairs, train, requests = design()
    return {
        "examples": task.fingerprint(train),
        "pairs": task.fingerprint(pairs),
        "requests": task.fingerprint(requests),
        "tables": task.fingerprint([tables(i, p) for i, p in enumerate(pairs)]),
        "batch": confirm.BATCH,
    }


def locked():
    if freeze() != json.loads(LOCK.read_bytes()):
        raise ValueError("Inputs changed")
    return design()


def _authorize(action, table, column, database, source):
    if action == sqlite3.SQLITE_READ:
        if table != "epochs":
            return sqlite3.SQLITE_DENY
        table = "eeg"
    return program_grade._authorize(action, table, column, database, source)


def correct(sql, spec, rows):
    expected = trial.reference(spec, rows)
    with closing(sqlite3.connect(":memory:", cached_statements=0)) as db:
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute(
            "CREATE TABLE epochs(person TEXT,condition TEXT,channel TEXT,trial INTEGER,baseline REAL,response REAL,artifact REAL,PRIMARY KEY(person,condition,channel,trial))"
        )
        db.executemany("INSERT INTO epochs VALUES(?,?,?,?,?,?,?)", rows)
        db.execute("PRAGMA query_only=ON")
        for key, value in program_grade._LIMITS.items():
            db.setlimit(key, value)
        db.set_authorizer(_authorize)
        ticks = count(1)
        db.set_progress_handler(lambda: next(ticks) >= 2000, 1000)
        try:
            cursor = db.execute(sql)
            if len(cursor.description) != 2:
                return False
            found = cursor.fetchmany(len(expected) + 1)
        except (sqlite3.Error, ValueError, OverflowError):
            return False
    if len(found) != len(expected) or {person for person, _ in found} != set(expected):
        return False
    for person, value in found:
        target = expected[person]
        if target is None:
            if value is not None:
                return False
        elif type(value) not in (float, int) or not isfinite(value) or abs(value - target) > 1e-5:
            return False
    return True


def audit():
    pairs, train, _ = locked()
    counts = Counter()
    seen = {chat[0]["content"] for _, _, chat in train}
    for i, (_, spec, chat) in enumerate(train):
        counts["training_and_validation"] += correct(chat[-1]["content"], spec, trial.rows(spec, i))
    for i, pair in enumerate(pairs):
        both = tables(i, pair)
        for j, spec in enumerate(pair):
            counts["gold"] += all(correct(trial.gold(spec), spec, t) for t in both)
            counts["swapped"] += all(correct(trial.gold(pair[1 - j]), spec, t) for t in both)
            counts["prompt_overlap"] += trial.prompt(spec, spec["question"]) in seen
    if counts != Counter(training_and_validation=1088, gold=64):
        raise ValueError(dict(counts))
    return dict(counts)


def score(path, *, hosted_requests=None):
    pairs, _, requests = locked()
    if hosted_requests is not None:
        requests = hosted_requests
    report = {}
    for row in program_run.verify(path, requests):
        i, j = map(int, row["id"].split("-"))
        spec = pairs[i][j]
        sql = program_score._strip(row["text"])
        passed = row["finish"] == "stop" and all(correct(sql, spec, t) for t in tables(i, pairs[i]))
        result = report.setdefault(row["arm"], {"by_task": {}, "pairs": [[] for _ in pairs], "truncated": 0})
        result["pairs"][i].append(passed)
        result["truncated"] += row["finish"] == "length"
        group = result["by_task"].setdefault(spec["metric"] + "_" + spec["summary"], {"passed": 0, "n": 0})
        group["passed"] += passed
        group["n"] += 1
    for result in report.values():
        result["complete"] = sum(map(all, result["pairs"]))
        result["requests"] = sum(sum(p) for p in result["pairs"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=["freeze", "audit", "export", "generate", "score"])
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--serving", type=Path)
    args = parser.parse_args()
    if args.op == "generate":
        receipt = json.loads((args.serving / "checkpoint.json").read_bytes())
        confirm.generate(
            args.serving / "adapter",
            args.answers,
            requests=locked()[2],
            retrained_sha256=receipt["adapter"]["adapter_model.safetensors"],
        )
        return
    if args.op == "export":
        for record in locked()[1]:
            sys.stdout.write(task.encode(record) + "\n")
        return
    if args.op == "score":
        with args.answers.open("rb") as f:
            result = {"answers_sha256": file_digest(f, "sha256").hexdigest(), "arms": score(args.answers)}
    else:
        result = freeze() if args.op == "freeze" else audit()
    sys.stdout.write(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
