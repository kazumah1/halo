"""Grade one SELECT against decimal references. Run model SQL only in a disposable offline, resource-limited container."""

import re
import sqlite3
from contextlib import closing
from decimal import ROUND_HALF_UP, Decimal
from itertools import count, product
from math import isfinite
from random import Random

_FIELDS = ("executed", "shape", "qc", "difference", "decision", "solve")
_FUNCTIONS = frozenset(
    [
        "abs",
        "avg",
        "coalesce",
        "count",
        "dense_rank",
        "first_value",
        "ifnull",
        "iif",
        "lag",
        "last_value",
        "lead",
        "length",
        "lower",
        "max",
        "min",
        "nullif",
        "rank",
        "round",
        "row_number",
        "sum",
        "total",
        "trim",
        "upper",
    ]
)
_LIMITS = {
    sqlite3.SQLITE_LIMIT_LENGTH: 8192,
    sqlite3.SQLITE_LIMIT_SQL_LENGTH: 8192,
    sqlite3.SQLITE_LIMIT_COLUMN: 32,
    sqlite3.SQLITE_LIMIT_EXPR_DEPTH: 48,
    sqlite3.SQLITE_LIMIT_COMPOUND_SELECT: 8,
    sqlite3.SQLITE_LIMIT_VDBE_OP: 4096,
    sqlite3.SQLITE_LIMIT_FUNCTION_ARG: 16,
    sqlite3.SQLITE_LIMIT_ATTACHED: 0,
    sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER: 0,
    sqlite3.SQLITE_LIMIT_TRIGGER_DEPTH: 0,
    sqlite3.SQLITE_LIMIT_WORKER_THREADS: 0,
}


def cohorts(case):
    """Generate two hidden tables from the pair's shared codebook and margin, independent of the requested edit."""
    conditions = case["conditions"]
    sites, features = case["sites"], case["features"]
    margin = int(100 * Decimal(str(case["margin"])))
    # Contrast in hundredths, minimum count probe, site probe, feature probe.
    probes = [(d, None, None, None) for d in (0, margin, -margin, margin - 1, 1 - margin, margin + 1, -margin - 1)]
    probes += [(None, n, None, None) for k in (8, 12, 16, 20, 24) for n in (k - 1, k)]
    probes += [(None, None, site, None) for site in sites]
    probes += [(None, None, None, feature) for feature in features]
    for replica in (0, 1):
        rng = Random(f"eeg-program-v1/{case['pair']}/{replica}")
        subjects = rng.sample(range(100000, 999999), len(probes))
        rows = []
        for i, (delta, threshold, bad_site, bad_feature) in enumerate(probes):
            for site, feature in product(sites, features):
                anchor = rng.randint(-500, 1100)
                difference = rng.randint(-650, 650) if delta is None else delta
                for side, condition in enumerate(conditions):
                    n = rng.randint(25, 90)
                    if side == (replica + i) % 2:
                        if threshold is not None:
                            n = threshold
                        elif site == bad_site or feature == bad_feature:
                            missing = site == bad_site if replica else feature == bad_feature
                            n = 0 if missing else rng.randint(1, 7)
                    value = (anchor + (difference if side == 0 else 0)) / 100 if n else None
                    rows.append((f"S{subjects[i]}", condition, site, feature, n, value))
        rng.shuffle(rows)
        yield rows


def _reference(case, rows):
    """Compute equal-site differences in decimal arithmetic without relying on SQLite aggregation."""
    cells = {}
    subjects = set()
    for who, condition, site, feature, n, value in rows:
        subjects.add(who)
        if feature == case["feature"]:
            cells[who, condition, site] = Decimal(str(n)), value
    first, second, sites = case["first"], case["second"], case["selected"]
    minimum, margin = Decimal(str(case["minimum"])), Decimal(str(case["margin"]))
    expected = {}
    for who in subjects:
        if any(cells[who, c, s][0] < minimum for c, s in product((first, second), sites)):
            expected[who] = None, "insufficient"
            continue
        total = sum(Decimal(str(cells[who, first, s][1])) - Decimal(str(cells[who, second, s][1])) for s in sites)
        diff = (total / len(sites)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
        expected[who] = diff, "higher" if diff > margin else "lower" if diff < -margin else "within"
    return expected


def _authorize(action, table, column, database, source):
    if (
        action == sqlite3.SQLITE_SELECT
        or (
            action == sqlite3.SQLITE_READ
            and table == "eeg"
            and (database == "main" or (database is None and column == ""))
        )
        or (action == sqlite3.SQLITE_FUNCTION and column in _FUNCTIONS)
    ):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _query(sql, rows, size):
    with closing(sqlite3.connect(":memory:", cached_statements=0)) as db:
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute(
            "CREATE TABLE eeg(subject TEXT, condition TEXT, site TEXT, feature TEXT, n INTEGER, value REAL, "
            "PRIMARY KEY(subject, condition, site, feature))"
        )
        db.executemany("INSERT INTO eeg VALUES(?, ?, ?, ?, ?, ?)", rows)
        db.execute("PRAGMA query_only=ON")
        for category, limit in _LIMITS.items():
            db.setlimit(category, limit)
        db.set_authorizer(_authorize)
        ticks = count(1)
        db.set_progress_handler(lambda: next(ticks) >= 2000, 1000)
        cursor = db.execute(sql)
        return len(cursor.description), cursor.fetchmany(size + 1)


def grade_rows(case, sql, rows):
    """Grade a single cohort in schema order. Fail malformed or incomplete subject sets as a whole."""
    metrics = dict.fromkeys(_FIELDS, False)
    if not isinstance(sql, str) or len(sql) > 8192 or not re.match(r"\s*(?:SELECT|WITH)\b", sql, re.ASCII | re.I):
        return metrics
    if not rows:
        raise ValueError("Empty evaluation cohort")
    expected = _reference(case, rows)
    try:
        width, result = _query(sql, rows, len(expected))
    except (sqlite3.Error, MemoryError, UnicodeError, ValueError, OverflowError):
        return metrics
    metrics["executed"] = True
    if width != 3 or len(result) != len(expected) or {row[0] for row in result} != expected.keys():
        return metrics
    metrics["shape"] = True
    metrics["qc"] = all(
        (value is None if expected[who][0] is None else type(value) in (int, float) and isfinite(value))
        for who, value, _ in result
    )
    metrics["difference"] = metrics["qc"] and all(
        value is None or Decimal(str(value)) == expected[who][0] for who, value, _ in result
    )
    metrics["decision"] = all(decision == expected[who][1] for who, _, decision in result)
    metrics["solve"] = metrics["difference"] and metrics["decision"]
    return metrics


def grade(case, sql):
    """Require each metric to pass on both counterfactual cohorts."""
    results = [grade_rows(case, sql, rows) for rows in cohorts(case)]
    return {key: all(result[key] for result in results) for key in _FIELDS}
