"""Grade paired epoch reports. Run model SQL only in a resource-limited offline container."""

import re
import sqlite3
from contextlib import closing
from itertools import count
from math import isfinite, sqrt
from statistics import fmean, variance

from projects.eeg.lab import epoch_study, epoch_tasks, program_grade


def _cohort(spec, rows):
    values = [d for d in epoch_tasks.reference(spec, rows).values() if d is not None]
    n = len(values)
    mean = fmean(values) if n else None
    report = spec["report"]
    if report == "positive":
        return n, mean, sum(d > 0 for d in values) / n if n else None
    var = variance(values) if n >= 2 else None
    if report == "variance":
        return n, mean, var
    se = sqrt(var / n) if var is not None else None
    if report == "se":
        return n, mean, se
    if report == "interval":
        if se is None:
            return n, mean, None, None
        return n, mean, mean - 1.96 * se, mean + 1.96 * se
    raise ValueError(f"Unknown report {report!r}")


def _authorize(action, table, column, database, source):
    if action == sqlite3.SQLITE_FUNCTION and column == "sqrt":
        return sqlite3.SQLITE_OK
    return epoch_study._authorize(action, table, column, database, source)


def _query(sql, rows):
    with closing(sqlite3.connect(":memory:", cached_statements=0)) as db:
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute(
            "CREATE TABLE epochs(person TEXT, condition TEXT, channel TEXT, trial INTEGER, baseline REAL, "
            "response REAL, artifact REAL, PRIMARY KEY(person,condition,channel,trial))"
        )
        db.executemany("INSERT INTO epochs VALUES(?,?,?,?,?,?,?)", rows)
        db.execute("PRAGMA query_only=ON")
        for key, value in program_grade._LIMITS.items():
            db.setlimit(key, value)
        db.set_authorizer(_authorize)
        ticks = count(1)
        db.set_progress_handler(lambda: next(ticks) >= 2000, 1000)
        return db.execute(sql).fetchmany(2)


def correct(sql, spec, rows) -> bool:
    """Require one cohort row in report order or the original per-person result."""
    if not isinstance(sql, str) or not re.match(r"\s*(?:SELECT|WITH)\b", sql, re.ASCII | re.I):
        return False
    try:
        if spec["report"] == "person":
            return epoch_study.correct(sql, spec, rows)
        expected = _cohort(spec, rows)
        result = _query(sql, rows)
    except (sqlite3.Error, MemoryError, UnicodeError, OverflowError):
        return False
    if len(result) != 1 or len(result[0]) != len(expected):
        return False
    n, *fields = result[0]
    if type(n) is not int or n != expected[0]:
        return False
    return all(
        value is None
        if target is None
        else type(value) in (int, float) and isfinite(value) and abs(value - target) <= 1e-5
        for value, target in zip(fields, expected[1:], strict=True)
    )
