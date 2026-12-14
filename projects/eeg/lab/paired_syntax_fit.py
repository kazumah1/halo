"""Target language rather than inventory order by changing only the contrast clause."""

import argparse
import sys
from pathlib import Path
from random import Random

import yaml

from projects.eeg.lab import paired_tasks

# Both members mention x first. The former asks x-y and the latter y-x.
FORMS = (
    ("Compute {x} minus {y}", "Subtract {x} from {y}"),
    ("Start with {x} and take away {y}", "Take {x} away from {y}"),
    ("From {x} subtract {y}", "The quantity {x} should be subtracted from {y}"),
    ("How much higher or lower is {x} than {y}", "Use {x} as baseline and give the signed difference for {y}"),
    ("Using {x} as the target, compare against reference {y}", "Use {x} as the reference for {y}"),
    ("Find the signed change to {x} from {y}", "Find the signed change from {x} to {y}"),
    ("Give {x} relative to {y} by subtraction", "Measure the difference with {x} subtracted from {y}"),
    ("For {x}, take {y} off its value", "For {x}, take its value off {y}"),
    ("Contrast {x} against {y} as a signed difference", "Subtract the value for {x} from that for {y}"),
    ("Take {x} and deduct {y}", "Deduct {x} from {y}"),
    ("Calculate {x} less {y}", "Treat {x} as the quantity to subtract from {y}"),
    ("What remains of {x} after removing {y}", "Remove {x} from {y} and report what remains"),
)


def examples():
    rng = Random(18092)
    for i, (split, spec, chat) in enumerate(paired_tasks.examples("balanced")):
        if i % 4 == 0:
            form = rng.choice(FORMS) if rng.random() < 0.8 else None
            swap = rng.randrange(2)
            names = [spec["first"], spec["second"]]
            x, y = names[::-1] if swap else names
        if form and split == "train":
            prefix, rest = chat[0]["content"].split("\n\n", 1)
            body, sep, inventory = rest.partition("\n")
            parts = body.split(". ")
            indexes = [j for j, p in enumerate(parts) if x in p and y in p]
            if len(indexes) != 1:
                raise ValueError("Ambiguous contrast")
            pos = indexes[0]
            before = parts[pos]
            clause = form[swap ^ (i % 4 // 2)].format(x=x, y=y)
            parts[pos] = clause + ("." if before.endswith(".") else "")
            chat[0]["content"] = prefix + "\n\n" + ". ".join(parts) + sep + inventory
        yield split, spec, chat


if __name__ == "__main__":
    from projects.eeg.lab import ministral_fit  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--train-with-preflight")
    args = parser.parse_args()
    config = yaml.safe_load(ministral_fit.RECIPE.read_bytes())
    data = ministral_fit.conversations(examples())
    digest = ministral_fit.prepare(args.tokenizer, config, conversations_by_split=data)
    sys.stdout.write(digest + "\n")
    if args.train_with_preflight:
        if digest != args.train_with_preflight:
            raise ValueError("Training inputs changed")
        ministral_fit.fit(config, digest)
