"""Zero-shot interface changes. Score untrusted SQL only inside a disposable, offline Docker container."""

import argparse
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from decimal import Decimal
from itertools import count
from math import isfinite
from pathlib import Path

from projects.eeg.lab import ministral_confirm as confirm
from projects.eeg.lab import (
    notes_study,
    preference_study,
    program_grade,
    program_run,
    program_score,
    program_train,
    task,
)

MODES = ("renamed", "summary")
ARMS = ("base", "varied")
_SCHEMA = "readings(person TEXT, phase TEXT, sensor TEXT, metric TEXT, trials INTEGER, estimate REAL)"
_RENAMED = f"""Return only one read-only SQLite query (SELECT or WITH), without fences or commentary.
Table {_SCHEMA}.
person is the subject, phase the condition, sensor the site, and metric the feature.
Each person has exactly one row per phase, sensor and metric combination. There are two phases.
Use the codes as stored, not their descriptions. trials is the usable count. estimate is NULL exactly when trials = 0.
Return three columns in order: person, difference, decision. Include each person exactly once.
If ANY requested cell has trials below the specified minimum, report NULL and 'insufficient' for that person.
Otherwise compute the first phase mean minus the second phase mean for the requested metric,
weighting requested sensors equally. Round this difference to four decimal places before comparing.
Report 'higher' if above the margin, 'lower' if below the negative margin and 'within' otherwise."""
_SUMMARY = program_train.SYSTEM.replace(
    "Return three columns in order: subject, difference, decision. Include each subject exactly once.",
    "First compute one signed difference and decision per subject as intermediate results.",
)
_GROUP = """Now summarize those results by decision instead of listing individual subjects.
Return only three columns in order: decision, number of subjects, mean signed difference.
Return one row per observed decision, including 'insufficient' with its subject count and NULL mean.
Average the signed four-decimal differences within each decision, giving each subject equal weight.
Return the mean unrounded or rounded to four decimal places. Omit decisions with zero subjects."""


def design(mode):
    if mode not in MODES or confirm.BATCH != 32:
        raise ValueError("Unexpected mode or batch size")
    pairs, _ = preference_study.design()
    jobs = []
    for key, body in confirm.jobs(pairs, []):
        if key["arm"] not in ARMS or key["repetition"] != 1:
            continue
        if key["group"] != "sql" or body["seed"] != 1042 or body["max_new_tokens"] != 768:
            raise ValueError("Unexpected sampling protocol")
        messages = body["messages"]
        if mode == "renamed":
            messages[0]["content"] = _RENAMED
        else:
            messages[0]["content"] = _SUMMARY
            messages[1]["content"] += "\n" + _GROUP
        jobs.append((key | {"request_sha256": task.fingerprint(body)}, body))
    if len(pairs) != 32 or len(jobs) != 128:
        raise ValueError("Expected 32 pairs and two methods")
    return pairs, jobs


def _expected(mode, case, rows):
    by_person = program_grade._reference(case, rows)
    if mode == "renamed":
        return by_person
    if mode != "summary":
        raise ValueError("Unknown mode")
    groups = defaultdict(list)
    for person in sorted(by_person):
        difference, decision = by_person[person]
        groups[decision].append(difference)
    return {
        decision: (len(values), None if decision == "insufficient" else sum(values) / len(values))
        for decision, values in groups.items()
    }


def freeze(mode):
    pairs, jobs = design(mode)
    targets = [
        (
            case["id"],
            task.fingerprint(rows),
            sorted((key, str(a), str(b)) for key, (a, b) in _expected(mode, case, rows).items()),
        )
        for case in notes_study.cases(pairs)
        for rows in program_grade.cohorts(case)
    ]
    return {
        "mode": mode,
        "pairs": task.fingerprint(pairs),
        "requests": task.fingerprint(jobs),
        "cohorts_and_targets": task.fingerprint(targets),
        "weights": confirm.WEIGHTS,
        "config": confirm.CONFIG,
        "batch": confirm.BATCH,
    }


def _locked(mode):
    expected = {
        "renamed": "bf8b7586f9a2ac40ea57d9618e817cf94f623099ed5aa798be56c7c0bf4be337",
        "summary": "ed6125cb835c74af7a79ffac2f643e912b6b485cfe8f97ed7ebb66845ddddd91",
    }
    if task.fingerprint(freeze(mode)) != expected[mode]:
        raise ValueError("Transfer study changed")
    return design(mode)


def _readings(action, table, column, database, source):
    if action == sqlite3.SQLITE_READ:
        if table != "readings":
            return sqlite3.SQLITE_DENY
        table = "eeg"
    return program_grade._authorize(action, table, column, database, source)


def _query_renamed(sql, rows, size):
    # Same limits and function policy as program_grade._query, with only the new physical table visible.
    with closing(sqlite3.connect(":memory:", cached_statements=0)) as db:
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("CREATE TABLE " + _SCHEMA[:-1] + ", PRIMARY KEY(person, phase, sensor, metric))")
        db.executemany("INSERT INTO readings VALUES(?, ?, ?, ?, ?, ?)", rows)
        db.execute("PRAGMA query_only=ON")
        for category, limit in program_grade._LIMITS.items():
            db.setlimit(category, limit)
        db.set_authorizer(_readings)
        ticks = count(1)
        db.set_progress_handler(lambda: next(ticks) >= 2000, 1000)
        cursor = db.execute(sql)
        return len(cursor.description), cursor.fetchmany(size + 1)


def _equal(value, expected, tolerance=0):
    if expected is None:
        return value is None
    return type(value) in (int, float) and isfinite(value) and abs(Decimal(str(value)) - expected) <= tolerance


def _grade(mode, case, sql, rows):
    metrics = dict.fromkeys(("executed", "shape", "solve"), False)
    if not isinstance(sql, str) or len(sql) > 8192 or not re.match(r"\s*(?:SELECT|WITH)\b", sql, re.ASCII | re.I):
        return metrics
    expected = _expected(mode, case, rows)
    query = _query_renamed if mode == "renamed" else program_grade._query
    try:
        width, result = query(sql, rows, len(expected))
    except (sqlite3.Error, MemoryError, UnicodeError, ValueError, OverflowError):
        return metrics
    metrics["executed"] = True
    if width != 3 or len(result) != len(expected) or {r[0] for r in result} != expected.keys():
        return metrics
    metrics["shape"] = True
    metrics["solve"] = all(
        _equal(a, expected[key][0])
        and (b == expected[key][1] if mode == "renamed" else _equal(b, expected[key][1], Decimal("0.00005")))
        for key, a, b in result
    )
    return metrics


def grade(mode, case, sql):
    checks = [_grade(mode, case, sql, rows) for rows in program_grade.cohorts(case)]
    return {k: all(item[k] for item in checks) for k in checks[0]}


def score(mode, path, *, with_example=None):
    pairs, jobs = _locked(mode)
    if with_example is not None:
        jobs = with_example
    records = {arm: {} for arm in ARMS}
    for row in program_run.verify(path, jobs):
        records[row["arm"]][row["id"]] = row
    results = {}
    for arm, answers in records.items():
        total = Counter()
        by_edit = defaultdict(Counter)
        for edit, a, b in pairs.values():
            trial = Counter(pairs=1, requests=2)
            for case in (a, b):
                row = answers[case["id"]]
                sql = program_score._strip(row["text"])
                trial.update(grade(mode, case, sql))
                trial.update(unwrapped=sql != row["text"], truncated=row["finish"] in ("length", "max_tokens"))
            trial["complete"] = int(trial["solve"] == 2)
            total.update(trial)
            by_edit[edit].update(trial)
        results[arm] = dict(total, by_edit=dict(by_edit))
    return {"mode": mode if with_example is None else mode + "_example", "arms": results}


def reference(mode, case):
    """Trusted control only. Neither reference nor execution feedback enters any model prompt."""
    sql = program_train.reference(case)
    if mode == "summary":
        return f"WITH people(who,delta,label) AS ({sql}) SELECT label, COUNT(*), AVG(delta) FROM people GROUP BY label"
    if mode != "renamed":
        raise ValueError("Unknown mode")
    names = {
        "eeg": "readings",
        "subject": "person",
        "condition": "phase",
        "site": "sensor",
        "feature": "metric",
        "n": "trials",
        "value": "estimate",
    }
    return re.sub(r"'[^']*'|\b\w+\b", lambda m: names.get(m[0], m[0]), sql)


def audit(mode):
    pairs, _ = _locked(mode)
    controls = Counter()
    for _, a, b in pairs.values():
        for case, other in ((a, b), (b, a)):
            controls.update(
                requests=1,
                gold=grade(mode, case, reference(mode, case))["solve"],
                swapped=grade(mode, case, reference(mode, other))["solve"],
            )
    return controls


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "score", "audit"))
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("path", nargs="?", type=Path)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.action == "generate":
        confirm.generate(args.adapter, args.path, requests=_locked(args.mode)[1])
    else:
        data = audit(args.mode) if args.action == "audit" else score(args.mode, args.path)
        sys.stdout.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
