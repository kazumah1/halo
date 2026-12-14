"""One prespecified intervention after the original external failure. No evaluation rows or case imports."""

import argparse
from pathlib import Path
from random import Random

from projects.eeg.lab import program_train as source
from projects.eeg.lab.synthesis import export

TASKS = (
    "melody recognition",
    "face familiarity",
    "reading difficulty",
    "navigation",
    "colour judgement",
    "resting attention",
)
SIGNALS = (
    "low beta",
    "high alpha",
    "slow theta",
    "Hjorth activity",
    "peak amplitude",
    "response latency",
    "P1",
    "N170",
    "ERP_area",
    "logAlpha",
    "rms_uV",
)
DIRECTIONS = source.DIRECTION + (
    "Compare {a} versus {b}, in that order.",
    "Subtract {b} from {a}.",
    "Compute {a} minus {b}.",
    "How much higher is {a} than {b}?",
    "Give me the change from {b} to {a}.",
    "Reference everything to {b}. I need the difference for {a}.",
)
FEATURES = (
    "Use the {f} measurement.",
    "The column feature should select {f}.",
    "I need {f} for every participant.",
    "The analysis is for {f}.",
    "Restrict the report to {f}.",
    "Please use {f} as the time slice.",
)
REGIONS = ("Use {s}.", "Only include {s}.", "Use the reading at {s}.", "Take the mean across {s}.")
QUALITY = (
    "Require {n} observations in each contributing cell.",
    "Reject if any channel or group has fewer than {n} valid epochs.",
    "Each site in both groups needs at least {n} trials.",
    "Use a per-cell floor of {n}.",
)
TOLERANCE = (
    "Allow a deviation of ±{m}.",
    "Use margin {m}.",
    "Cutoffs are -{m} and +{m}.",
    "Tolerance {m} in either direction.",
)


def varied(rng, i):
    groups, leads, _ = rng.choice(source.DOMAINS)
    a, b = rng.sample(groups, 2)
    sites = rng.sample(leads, rng.randint(1, 3))
    start = rng.randrange(3, 49) * 10
    unit = rng.choice(("ms", " ms", "msec"))
    window = f"{start}-{start + rng.choice((40, 90, 170, 220))}{unit}"
    measures = rng.sample(SIGNALS, 2) + [window]
    f = rng.choice(measures + [window])
    n = rng.choice((8, 12, 16, 20, 24))
    m = rng.choice(("0.15", "0.25", "0.4", "0.60", "0.8", "1.5"))
    s = rng.choice((", ", " and ", " + ")).join(sites)
    parts = [
        rng.choice(DIRECTIONS).format(a=a, b=b),
        rng.choice(FEATURES if f == window else FEATURES[:-1]).format(f=f),
        rng.choice(REGIONS[:3] if len(sites) == 1 else REGIONS).format(s=s),
        rng.choice(QUALITY).format(n=n),
        rng.choice(TOLERANCE).format(m=m),
    ]
    if rng.random() < 0.5:
        parts.append("Available features are " + ", ".join(rng.sample(measures, 3)) + ".")
    rng.shuffle(parts)
    return {
        "id": f"varied-{i}",
        "pair": f"study-{i}",
        "conditions": list(groups),
        "sites": list(leads),
        "features": measures,
        "first": a,
        "second": b,
        "selected": sites,
        "feature": f,
        "minimum": n,
        "margin": m,
        "question": f"For the {rng.choice(TASKS)} experiment, return one row per subject. " + " ".join(parts),
    }


def examples():
    prompts, answers = set(), set()
    for split, seed, total in (("train", 472906, 1024), ("validation", 773216, 64)):
        rng = Random(seed)
        for _ in range(total):
            builder = source.build if rng.random() < 0.4 else varied
            while True:
                c = builder(rng, len(prompts))
                answer = source.reference(c)
                if c["question"] not in prompts and answer not in answers:
                    break
            prompts.add(c["question"])
            answers.add(answer)
            yield split, c, source.messages(c) + [{"role": "assistant", "content": answer}]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    export(parser.parse_args().root, source=examples)
