"""A single Halo adapter trained with inventories, syntax, contextual distractors and plain questions."""

import argparse
import json
import sys
from pathlib import Path
from random import Random

import yaml

from projects.eeg.lab import epoch_tasks, paired_context_fit, paired_syntax_fit, paired_tasks, task

LOCK = Path(__file__).with_name("unified_lock.json")
EXAMPLES = Path(__file__).resolve().parents[3] / "examples/sft/ministral3"
SEEDS = (42, 73)
STUDIES = (
    "shape sorting",
    "phrase recall",
    "pitch discrimination",
    "cue association",
    "language switching",
    "action observation",
    "sound detection",
    "movement planning",
    "target selection",
    "attention shifting",
)
FORMS = (
    ("Compute {x} minus {y}", "Subtract {x} from {y}"),
    (
        "Use {x} as the positive term and {y} as the negative term",
        "Use {x} as the negative term and {y} as the positive term",
    ),
    ("Contrast {x} and {y}, first less second", "Contrast {x} and {y}, second less first"),
    ("For {x} and {y}, deduct the second from the first", "For {x} and {y}, deduct the first from the second"),
    ("Start at {x} and remove {y}", "Start at minus {x} and add {y}"),
    (
        "Give the signed change ending at {x}, measured from {y}",
        "Give the signed change starting at {x}, ending at {y}",
    ),
    ("Compute {x} - {y}", "Compute -{x} + {y}"),
    ("Put weight +1 on {x} and -1 on {y}", "Put weight -1 on {x} and +1 on {y}"),
    (
        "Measure {x} above reference {y}, keeping the sign",
        "Use reference {x} to calculate the signed contrast for {y}",
    ),
    ("Calculate {x} with {y} taken away", "Take {x} away from {y}"),
)


def _name(rng):
    first = rng.choice("BCDFGHJKLMNPRSTVXZ") + rng.choice(("ena", "ori", "uva", "asal", "imo", "ela", "anu", "ello"))
    return first + rng.choice(("", "", "", " item", " cue", " panel", " phrase", " sound"))


def extra():
    """New quartets. Preserve the original held-back peak combinations."""
    rng = Random(874264)
    for i in range(224):
        a, b = _name(rng), _name(rng)
        while a.casefold() in b.casefold() or b.casefold() in a.casefold():
            b = _name(rng)
        report = "person" if i % 2 == 0 else paired_tasks.REPORTS[i // 2 % 4]
        metric, summary = epoch_tasks._TRAIN[i // 2 % 3]
        if summary == "peak" and report == "interval":
            summary = "mean"
        site = rng.choice(epoch_tasks.CHANNELS)
        limit = rng.randint(35, 165)
        minimum = rng.choice((*epoch_tasks.MINIMUMS, 24, 28, 32, 36))
        spec = {
            "first": a,
            "second": b,
            "channel": site,
            "limit": limit,
            "minimum": minimum,
            "metric": metric,
            "summary": summary,
            "report": report,
        }
        measure = (
            rng.choice(("percent power change", "power"))
            if metric == "power"
            else rng.choice(("baseline-corrected voltage", "ERP", "response minus baseline"))
        )
        agg = (
            rng.choice(("largest signed", "maximum", "peak")) if summary == "peak" else rng.choice(("average", "mean"))
        )
        context = rng.choice(
            (
                "During {} at {}, ",
                "For the {} at {}, ",
                "In the {} experiment on {}, ",
                "We're studying {}. At {}, ",
                "With these {} epochs from {}, ",
            )
        ).format(rng.choice(STUDIES), site)
        params = rng.choice(
            (
                f"Use the {agg} {measure} across trials. Retain artifact up to {limit} microvolts and require {minimum} or more trials per condition.",
                f"Allow at most {limit} µV of artifact. Take the {agg} of trial {measure} values with at least {minimum} usable trials for each condition.",
                f"Work with {measure}. Choose the {agg} across accepted trials. Cap artifact at {limit} and require at least {minimum} kept per condition.",
            )
        )
        form = rng.choice(FORMS + paired_syntax_fit.FORMS[:3])
        swap = rng.randrange(2)
        x, y = (b, a) if swap else (a, b)
        lead = rng.choice((True, False))
        plain = rng.randrange(3) == 0
        signed = metric == "erp" and rng.randrange(2) == 1
        follow = "" if report == "person" else " " + rng.choice(paired_tasks._FOLLOW[report])
        for direction in (0, 1):
            target = paired_tasks.opposite(spec) if direction else spec
            clause = form[direction ^ swap].format(x=x, y=y) + "."
            q = context + (clause + " " + params if lead else params + " " + clause) + follow
            for order in (0, 1):
                labels = ([b, a] if order else [a, b]) if not plain or order else []
                prompt = paired_tasks.prompt(target, q, labels)
                if signed:
                    prompt = prompt.replace(
                        "All baselines are positive.", "Both baseline and response are signed voltages."
                    ).replace(
                        "Power means 100.0 * (response - baseline) / baseline per trial.",
                        "Use voltage differences without division.",
                    )
                yield (
                    "train",
                    target,
                    [{"role": "user", "content": prompt}, {"role": "assistant", "content": paired_tasks.gold(target)}],
                )
    for i in range(128, 256):
        q, a = paired_context_fit._other(i)
        yield "train", {"report": "other"}, [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


def examples():
    for source in (paired_tasks.examples("balanced"), paired_context_fit.examples(), extra()):
        for split, spec, chat in source:
            if split == "train":
                if spec["report"] != "other":
                    chat[0]["content"] = chat[0]["content"].replace(
                        "first condition summary minus second condition summary",
                        "the signed difference in the requested subtraction direction",
                    )
                yield split, spec, chat
    yield from (row for row in paired_tasks.examples("balanced") if row[0] == "test")


def recipe(seed):
    return EXAMPLES / f"ministral-3b-eeg-unified-{seed}.yaml"


def freeze():
    return {
        "examples": task.fingerprint(list(examples())),
        "recipes": {str(s): task.fingerprint(yaml.safe_load(recipe(s).read_bytes())) for s in SEEDS},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--train-with-preflight")
    args = parser.parse_args()
    if json.loads(LOCK.read_bytes()) != freeze():
        raise ValueError("Unified inputs differ")
    from projects.eeg.lab import ministral_fit  # noqa: PLC0415

    config = yaml.safe_load(recipe(args.seed).read_bytes())
    data = ministral_fit.conversations(examples(), train_rows=3072)
    digest = ministral_fit.prepare(args.tokenizer, config, conversations_by_split=data, recipe=recipe(args.seed))
    sys.stdout.write(digest + "\n")
    if args.train_with_preflight:
        if args.train_with_preflight != digest:
            raise ValueError("Unexpected inputs")
        ministral_fit.fit(config, digest, recipe=recipe(args.seed), output=Path(f"/checkpoints/seed-{args.seed}"))
