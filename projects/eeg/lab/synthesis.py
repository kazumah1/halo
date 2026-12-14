"""Generate development-only training tables without loading any evaluation material."""

import argparse
from itertools import product
from pathlib import Path
from random import Random

from projects.eeg.lab.task import encode, messages, solve

FAMILIES = {
    "erp": (("target", "standard"), ("Cz", "Pz", "Fz", "CPz"), ("300-600ms", "100-200ms"), "mean voltage (uV)"),
    "mu": (("left", "right"), ("C3", "C4", "Cz", "FCz"), ("mu", "beta"), "motor log power (dB)"),
    "alpha": (("open", "closed"), ("O1", "O2", "P3", "P4"), ("alpha", "beta"), "resting log power (dB)"),
}
TEMPLATES = [
    "Measure {unit} for {a} minus {b} on {sites}, feature {f}. At least {n} usable observations apiece. Use a margin of {m}.",
    "With {b} as reference, how does {a} compare for {f} at {sites}? Compare {unit} using tolerance {m}. Require n >= {n} throughout.",
    "I need the change from {b} to {a} ({unit}). Look at {sites} in {f}. Count differences within ±{m} as similar. Require {n} or more per cell.",
    "At {sites}, contrast the {f} {unit} in {a} relative to {b}. Ignore any other lead. Need a minimum of {n} accepted segments per measurement. Tolerance {m}.",
    "Only {f} matters. Compare {unit} on {sites} with a {m} dead band either side of zero. Subtract {b} from {a}. Every cell needs {n} valid samples.",
    "The reference is {b}. Compute {a} against it for {unit}, {f}. Use {sites}, with {n} as the smallest allowed count. Margin = {m}.",
]


def build(rng, i):
    family = list(FAMILIES)[i % 3]
    names, sites, features, unit = FAMILIES[family]
    a, b = names if rng.choice([True, False]) else names[::-1]
    f = rng.choice(features)
    chosen = [rng.choice(sites)] if family == "mu" or rng.random() < 0.45 else rng.sample(sites, 2)
    if (family == "erp" and f == "300-600ms" and set(chosen) == {"Cz", "Pz"}) or (
        family == "alpha" and a == "open" and set(chosen) == {"O1", "O2"}
    ):
        chosen = chosen[:1]
    if rng.random() < 0.4:
        a, b = rng.sample(["A", "B", "cue_X", "cue_Y", "run1", "run2", "ref", "test"], 2)
    n = rng.choice([8, 10, 12, 15, 16, 20, 24, 25, 30, 32, 40, 45, 50])
    m = rng.choice([0, 0.2, 0.5, 0.8, 1, 1.5, 2, 2.5, 3])
    question = rng.choice(TEMPLATES).format(a=a, b=b, unit=unit, f=f, sites=" and ".join(chosen), n=n, m=m)
    subset = list(sites)
    if rng.random() < 0.55:
        subset.remove(rng.choice([s for s in sites if s not in chosen]))
    if len(chosen) == 1 and rng.random() < 0.5:
        subset.remove(rng.choice([s for s in subset if s not in chosen]))
    rows = []
    mode = rng.choice(["insufficient"] * 3 + ["boundary", "close", "free", "free", "free", "free", "free"])
    bad = rng.sample(list(product((a, b), chosen)), rng.choice([1, 1, 2])) if mode == "insufficient" else []
    for s, feature in product(subset, features):
        ref = rng.randint(-90, 125)
        delta = rng.randint(-80, 80)
        if s in chosen and feature == f:
            if mode == "boundary":
                delta = round(m * 10)
            if mode == "close":
                delta = rng.randint(-round(m * 10), round(m * 10))
        for c in (a, b):
            count = n + rng.choice([0, 1, 2, 5, 10, 15, 23, 36])
            if (feature == f and (c, s) in bad) or ((feature != f or s not in chosen) and rng.random() < 0.4):
                count = n - rng.randint(1, min(n - 1, 7))
            rows.append(
                {
                    "condition": c,
                    "site": s,
                    "feature": feature,
                    "n": count,
                    "value": (ref + (delta if c == a else 0)) / 10,
                }
            )
    rng.shuffle(rows)
    return {
        "id": f"lab-{i}",
        "family": family,
        "question": question,
        "rows": rows,
        "first": a,
        "second": b,
        "sites": chosen,
        "feature": f,
        "minimum": n,
        "margin": m,
    }


def examples():
    rng = Random(830621)
    for i in range(1088):
        case = build(rng, i)
        answer = solve(case["rows"], case)
        chat = messages(case, checklist=rng.random() < 0.5)
        chat.append({"role": "assistant", "content": encode(answer)})
        yield "train" if i < 1024 else "validation", case, chat


def export(root, *, source=examples):
    root.mkdir(parents=True)
    for split in ("train", "validation"):
        with (root / f"{split}.jsonl").open("x") as stream:
            for part, case, chat in source():
                if part == split:
                    stream.write(encode({"id": case["id"], "messages": chat, "tools": []}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    export(parser.parse_args().root)
