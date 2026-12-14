"""Scripted trial-level SQL demonstrations and independent synthetic test tables. No query execution."""

from collections import defaultdict
from decimal import Decimal
from random import Random

CONDITIONS = (
    ("novel", "familiar"),
    ("congruent", "conflict"),
    ("reward", "loss"),
    ("cue A", "cue B"),
    ("left hand", "right hand"),
    ("standard", "deviant"),
    ("word", "picture"),
    ("high load", "low load"),
    ("go", "stop"),
    ("rare tone", "common tone"),
    ("valid", "invalid"),
    ("attended", "ignored"),
)
CHANNELS = ("Fz", "Cz", "Pz", "Oz", "C3", "C4", "PO7", "PO8", "F3", "F4", "FCz", "CPz", "O1", "O2")
LIMITS = (5, 10, 15, 20, 25, 30, 40, 50)
MINIMUMS = (2, 3, 4, 5, 6, 8, 10, 12, 16, 20)
_TRAIN = (("erp", "mean"), ("erp", "peak"), ("power", "mean"))
_RULES = """Return only one read-only SQLite query (SELECT or WITH), without fences or commentary.
Table epochs(person TEXT, condition TEXT, channel TEXT, trial INTEGER, baseline REAL, response REAL, artifact REAL).
Each trial is unique within person, condition and channel. All baselines are positive. No input is NULL.
Use the requested channel. Retain trials with artifact at or below the stated limit.
ERP means response minus baseline per trial. Power means 100.0 * (response - baseline) / baseline per trial.
Summarize the retained trial values separately for each person and condition. Mean is the arithmetic average.
Peak is the largest signed trial value. Use only the requested metric and summary, without rounding.
Return two columns in order: person, first condition summary minus second condition summary.
Include every person in epochs once. Return NULL for the difference if either condition has fewer
than the required retained trials, including if any requested data are absent."""


def prompt(spec, question):
    # Deliberately do not serialize the reference fields, even to supply a codebook.
    return _RULES + "\n\n" + question


def _literal(value):
    return "'" + value.replace("'", "''") + "'"


def gold(spec):
    """Render the trusted assistant target. Keep the denominator inside the per-trial expression."""
    metric = {"erp": "response - baseline", "power": "100.0 * (response - baseline) / baseline"}[spec["metric"]]
    agg = {"mean": "AVG", "peak": "MAX"}[spec["summary"]]
    minimum = spec["minimum"]
    return f"""WITH retained AS (
 SELECT person,
 CASE WHEN channel = {_literal(spec["channel"])} AND artifact <= {spec["limit"]}
      AND condition = {_literal(spec["first"])} THEN {metric} END AS a,
 CASE WHEN channel = {_literal(spec["channel"])} AND artifact <= {spec["limit"]}
      AND condition = {_literal(spec["second"])} THEN {metric} END AS b
 FROM epochs
)
SELECT person, CASE WHEN COUNT(a) >= {minimum} AND COUNT(b) >= {minimum}
 THEN {agg}(a) - {agg}(b) END AS difference
FROM retained GROUP BY person"""


def _question(spec, rng):
    a, b = spec["first"], spec["second"]
    channel, limit, minimum = spec["channel"], spec["limit"], spec["minimum"]
    metric = rng.choice(
        {"erp": ("ERP", "baseline-corrected ERP"), "power": ("power", "percent power change")}[spec["metric"]]
    )
    summary = rng.choice({"mean": ("mean", "average"), "peak": ("peak", "maximum")}[spec["summary"]])
    parts = [
        rng.choice(
            (
                f"Compute {a} minus {b}.",
                f"Subtract {b} from {a}.",
                f"Use {b} as reference for {a}.",
                f"Give me the difference between {a} and {b}, in that order.",
                f"Start with {a} and take away {b}.",
            )
        ),
        rng.choice(
            (
                f"Use the {summary} {metric} at {channel}.",
                f"On {channel}, I need the {summary} of the {metric} values.",
                f"For {metric}, report the {summary} at electrode {channel}.",
                f"Channel {channel}, {summary} {metric} please.",
            )
        ),
        rng.choice(
            (
                f"Discard trials with artifact above {limit}.",
                f"Set the artifact limit to {limit}.",
                f"Allow artifact up to and including {limit}.",
                f"Keep trials with artifact <= {limit}.",
            )
        ),
        rng.choice(
            (
                f"Require at least {minimum} usable trials per condition.",
                f"Each condition needs {minimum} or more retained trials.",
                f"Set the minimum to {minimum} accepted trials in each condition.",
            )
        ),
    ]
    rng.shuffle(parts)
    return " ".join(parts)


def examples():
    for split, size, labels, seed in (
        ("train", 1024, CONDITIONS, 517902),
        ("test", 64, (("slow", "fast"), ("match", "mismatch"), ("image A", "image B")), 817462),
    ):
        rng = Random(seed)
        tasks = [_TRAIN[i % len(_TRAIN)] for i in range(size)]
        rng.shuffle(tasks)
        seen = set()
        for metric, summary in tasks:
            while True:
                first, second = rng.sample(rng.choice(labels), 2)
                spec = {
                    "metric": metric,
                    "summary": summary,
                    "first": first,
                    "second": second,
                    "channel": rng.choice(CHANNELS),
                    "limit": rng.choice(LIMITS),
                    "minimum": rng.choice(MINIMUMS),
                }
                key = tuple(spec.values())
                if key not in seen:
                    seen.add(key)
                    break
            yield (
                split,
                spec,
                [
                    {"role": "user", "content": prompt(spec, _question(spec, rng))},
                    {"role": "assistant", "content": gold(spec)},
                ],
            )


def rows(spec, seed, *, channels=None):
    """Generate boundary, missing, negative-only and variable-baseline examples without model outputs."""
    rng = Random(seed)
    target, threshold, minimum = spec["channel"], spec["limit"], spec["minimum"]
    labels = list(dict.fromkeys([target, *(channels or [])]))
    if len(labels) < 2:
        labels.append(next(ch for ch in CHANNELS if ch != target))
    m = minimum
    counts = [(m, m), (m - 1, m + 2), (m + 1, m - 1), (m + 4, m + 1), (m + 2, m + 3), (0, 0), (None, m), (None, None)]
    table = []
    for i, person in enumerate(rng.sample(range(10000, 99999), len(counts))):
        for channel in labels:
            for side, condition in enumerate((spec["first"], spec["second"])):
                kept = counts[i][side] if channel == target else rng.randint(m + 1, m + 5)
                if kept is None:
                    continue
                for trial in range(1, kept + 3):
                    baseline = rng.randint(60, 240)
                    delta = rng.randint(-50, 90)
                    if i == 4:
                        delta = -rng.randint(1, 50)
                    if trial > kept:
                        artifact = threshold + trial - kept
                        delta = 1000 + 200 * side
                    else:
                        artifact = threshold if trial == kept else rng.randint(0, threshold)
                    table.append(
                        (
                            f"P{person}",
                            condition,
                            channel,
                            trial,
                            baseline / 10,
                            (baseline + delta) / 10,
                            float(artifact),
                        )
                    )
    rng.shuffle(table)
    return table


def reference(spec, table):
    """Compute the mathematical target from retained trial values, independently of the SQL renderer."""
    people = set()
    groups = defaultdict(list)
    for person, condition, channel, _, baseline, response, artifact in table:
        people.add(person)
        if channel == spec["channel"] and artifact <= spec["limit"]:
            base = Decimal(str(baseline))
            change = Decimal(str(response)) - base
            if spec["metric"] == "power":
                change = Decimal(100) * change / base
            groups[person, condition].append(change)
    result = {}
    for person in sorted(people):
        first, second = (groups[person, spec[k]] for k in ("first", "second"))
        if min(len(first), len(second)) < spec["minimum"]:
            result[person] = None
        elif spec["summary"] == "peak":
            result[person] = float(max(first) - max(second))
        else:
            result[person] = float(sum(first) / len(first) - sum(second) / len(second))
    return result
