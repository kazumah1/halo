"""Deterministic supervised examples for analysis programs, without any participant data."""

import argparse
from pathlib import Path
from random import Random

from projects.eeg.lab.synthesis import export

SYSTEM = """Return only one read-only SQLite query (SELECT or WITH), without fences or commentary.
Table eeg(subject TEXT, condition TEXT, site TEXT, feature TEXT, n INTEGER, value REAL).
Each subject has exactly one row per condition, site and feature combination. There are two conditions.
Use the codes as stored, not their descriptions. n is the usable count. value is NULL exactly when n = 0.
Return three columns in order: subject, difference, decision. Include each subject exactly once.
If ANY requested cell has n below the specified minimum, report NULL and 'insufficient' for that subject.
Otherwise compute the first condition mean minus the second condition mean for the requested feature,
weighting requested sites equally. Round this difference to four decimal places before comparing.
Report 'higher' if above the margin, 'lower' if below the negative margin and 'within' otherwise."""

DOMAINS = (
    (("flash", "checkerboard"), ("O1", "O2", "Oz", "POz"), ("peak latency", "evoked amplitude", "total power")),
    (("music", "silence"), ("T7", "T8", "FT9", "FT10"), ("spectral slope", "band energy", "noise floor")),
    (("focus", "relax"), ("AF3", "AF4", "FC1", "FC2"), ("alpha ratio", "mean voltage", "peak frequency")),
    (("easy", "hard"), ("P3", "P4", "FCz", "CPz"), ("theta ratio", "gamma power", "late potential")),
)
DIRECTION = (
    "Estimate {a} relative to {b} (active minus control).",
    "Start from {a} and take away {b}.",
    "I want {b} subtracted from {a}.",
    "Use {b} as baseline and {a} as active. Report active less baseline.",
    "Compute {a} - {b}.",
)


def _map(rng, names, prefix, coded):
    keys = rng.sample(names, len(names))
    codes = [f"{prefix}{i}" for i in rng.sample(range(100, 999), len(keys))] if coded else keys
    return dict(zip(keys, codes, strict=True))


def build(rng, i):
    labels = rng.choice(DOMAINS)
    coded = rng.random() < 0.8
    conditions, sites, features = [_map(rng, names, p, coded) for names, p in zip(labels, "ABC", strict=True)]
    a, b = rng.sample(list(conditions), 2)
    selected = rng.sample(list(sites), rng.randint(1, 3))
    feature = rng.choice(list(features))
    minimum = rng.choice((8, 12, 16, 20, 24))
    margin = rng.choice(("0.10", "0.20", "0.30", "0.50", "0.75", "1.25"))
    keys = []
    if coded:
        for mapping in (conditions, sites, features):
            if rng.randrange(2):
                keys.append(", ".join(f"{k} = {v}" for k, v in mapping.items()))
            else:
                keys.append(", ".join(f"{v} means {k}" for k, v in mapping.items()))
        rng.shuffle(keys)
    parts = [
        rng.choice(DIRECTION).format(a=a, b=b),
        f"Analyze {feature} over {', '.join(selected)}.",
        f"Minimum count per cell {minimum}. Symmetric margin {margin}.",
        *[key + "." for key in keys],
    ]
    rng.shuffle(parts)
    return {
        "id": f"train-program-{i}",
        "pair": f"training-{i}",
        "question": " ".join(parts),
        "conditions": list(conditions.values()),
        "sites": list(sites.values()),
        "features": list(features.values()),
        "first": conditions[a],
        "second": conditions[b],
        "selected": [sites[x] for x in selected],
        "feature": features[feature],
        "minimum": minimum,
        "margin": margin,
    }


def reference(c):
    """Render a demonstration from known training labels. Never used to fix predictions."""
    sites = ", ".join("'" + s.replace("'", "''") + "'" for s in c["selected"])
    return f"""WITH scores AS (
 SELECT subject, MIN(n) AS count_min,
 ROUND(AVG(CASE WHEN condition = '{c["first"]}' THEN value END)
     - AVG(CASE WHEN condition = '{c["second"]}' THEN value END), 4) AS diff
 FROM eeg
 WHERE feature = '{c["feature"]}' AND site IN ({sites})
 GROUP BY subject
)
SELECT subject, CASE WHEN count_min >= {c["minimum"]} THEN diff END,
 CASE WHEN count_min < {c["minimum"]} THEN 'insufficient'
      WHEN diff > {c["margin"]} THEN 'higher'
      WHEN diff < -{c["margin"]} THEN 'lower'
      ELSE 'within' END
FROM scores"""


def messages(case, demonstration=False):
    chat = [{"role": "system", "content": SYSTEM}]
    if demonstration:
        sample = build(Random(302), -1)
        chat.extend(
            [{"role": "user", "content": sample["question"]}, {"role": "assistant", "content": reference(sample)}]
        )
    chat.append({"role": "user", "content": case["question"]})
    return chat


def examples():
    seen = set()
    for split, seed, n in (("train", 951473, 1024), ("validation", 158349, 64)):
        rng = Random(seed)
        for _ in range(n):
            case = build(rng, len(seen))
            if case["question"] in seen:
                raise ValueError("Repeated question")
            seen.add(case["question"])
            yield split, case, messages(case) + [{"role": "assistant", "content": reference(case)}]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    export(parser.parse_args().root, source=examples)
