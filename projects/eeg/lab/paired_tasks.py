"""Balanced direction examples for single-participant and paired cohort SQL."""

import json
from pathlib import Path
from random import Random

from projects.eeg.lab import epoch_tasks as trial
from projects.eeg.lab import task

REPORTS = ("variance", "se", "interval", "positive")
POLICIES = ("bare", "balanced")
_EXTRA = """Use the per-person difference defined above as an intermediate value. For a cohort request return only
one row for the cohort. Exclude people with a NULL difference. Return the integer count of complete pairs,
their mean difference and the requested statistic, in that order. Give both lower and upper endpoints
for an interval. Variance is sample variance. Standard error is sqrt(sample variance / count).
Use mean +/- 1.96 times standard error for an approximate 95% normal interval. A positive fraction
counts differences strictly above zero divided by the count. Return NULL for undefined quantities."""
_FOLLOW = {
    "variance": (
        "Give the sample variance across complete pairs.",
        "Report the cohort sample variance of the differences.",
        "Estimate between-person sample variance for paired observations.",
    ),
    "se": (
        "For the cohort give the standard error of the mean difference.",
        "Calculate paired standard error.",
        "Report the SE for the mean of the complete paired contrasts.",
    ),
    "interval": (
        "Estimate the 95% normal interval for the paired mean.",
        "Give the two 95% confidence limits on the cohort mean contrast.",
        "Include the approximate 95% confidence interval across people.",
    ),
    "positive": (
        "Give the fraction of positive differences across the cohort.",
        "Report the share of complete pairs strictly above zero.",
        "Include the proportion of people whose contrast is positive.",
    ),
}
_NAMES = (
    "Amber",
    "Slate",
    "Teal",
    "Blue",
    "Red",
    "Green",
    "Gold",
    "Silver",
    "Onyx",
    "Quartz",
    "Day",
    "Night",
    "North",
    "South",
    "High",
    "Low",
    "Fast",
    "Slow",
    "Deep",
    "Soft",
)
_NOUNS = (
    "cue",
    "object",
    "square",
    "ring",
    "tone",
    "trial",
    "face",
    "shape",
    "A",
    "B",
    "word",
    "block",
    "stimulus",
    "sound",
    "1",
    "2",
    "3",
    "4",
)


def opposite(spec):
    return spec | {"first": spec["second"], "second": spec["first"]}


def prompt(spec, question, labels):
    prefix = trial._RULES
    if spec["report"] != "person":
        prefix += "\n" + _EXTRA
    text = prefix + "\n\n" + question
    if labels:
        text += "\nComplete list of stored condition names: " + task.encode(labels)
    return text


def gold(spec):
    query = trial.gold(spec)
    if spec["report"] == "person":
        return query
    left, right = query.split("\nSELECT person,")
    tail = {
        "variance": "v",
        "se": "sqrt(v / n)",
        "interval": "m - 1.96 * sqrt(v / n), m + 1.96 * sqrt(v / n)",
        "positive": "p",
    }[spec["report"]]
    return f"""{left}, paired AS (
SELECT person,{right}
), stats AS (
 SELECT COUNT(difference) AS n, AVG(difference) AS m,
 AVG(CASE WHEN difference > 0 THEN 1.0 ELSE 0.0 END) AS p,
 CASE WHEN COUNT(difference) > 1 THEN
 SUM((difference - center) * (difference - center)) / (COUNT(difference) - 1) END AS v
 FROM (SELECT difference, (SELECT AVG(difference) FROM paired) AS center
       FROM paired WHERE difference IS NOT NULL)
)
SELECT n, m, {tail} FROM stats"""


def examples(policy):
    if policy not in POLICIES:
        raise ValueError(policy)
    for split, groups, seed in (("train", 256, 239104), ("test", 16, 800457)):
        rng = Random(seed)
        for i in range(groups):
            report = "person" if i % 2 == 0 else REPORTS[(i // 2) % 4]
            metric, summary = trial._TRAIN[(i // 2) % 3]
            if report == "interval" and summary == "peak":
                metric, summary = "power", "mean"

            def name(rng=rng, split=split):
                return (
                    rng.choice(_NAMES) + " " + rng.choice(_NOUNS)
                    if split == "train"
                    else f"validation {rng.randrange(99999)}"
                )

            a, b = name(), name()
            while a == b:
                b = name()
            spec = {
                "metric": metric,
                "summary": summary,
                "first": a,
                "second": b,
                "channel": rng.choice(trial.CHANNELS),
                "limit": rng.randrange(5, 91),
                "minimum": rng.choice(trial.MINIMUMS),
                "report": report,
            }
            # A quartet crosses the requested contrast and the presentation order.
            # Both fits receive the same target strings in the same order.
            for current in (spec, opposite(spec)):
                q = trial._question(current, rng)
                if report != "person":
                    q += " " + rng.choice(_FOLLOW[report])
                for j, labels in enumerate(([a, b], [b, a])):
                    visible = policy == "balanced" and (i // 8 % 4 != 0 or j != i % 2)
                    text = prompt(current, q, labels if visible else [])
                    yield (
                        split,
                        current,
                        [{"role": "user", "content": text}, {"role": "assistant", "content": gold(current)}],
                    )


def evaluation():
    questions = json.loads(Path(__file__).with_name("paired_voice.json").read_bytes())
    extras = json.loads(Path(__file__).with_name("paired_reports.json").read_bytes())
    for i, row in enumerate(questions):
        spec = {k: v for k, v in row.items() if k not in ("question", "reverse")}
        for report in ("person", *REPORTS):
            for direction, key in enumerate(("question", "reverse")):
                current = (opposite(spec) if direction else spec) | {"report": report}
                q = row[key]
                if report != "person":
                    q += " " + extras[report][i % 8]
                for order in ("bare", "aligned", "opposed") if report == "person" else ("aligned", "opposed"):
                    names = [current["first"], current["second"]]
                    labels = {"bare": [], "aligned": names, "opposed": names[::-1]}[order]
                    yield f"{i}-{report}-{direction}-{order}", current, prompt(current, q, labels)
