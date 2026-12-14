"""Exploratory mixed fit with single-word conditions, incidental context and short non-EEG tasks."""

import argparse
import sys
from pathlib import Path
from random import Random

import yaml

from projects.eeg.lab import paired_syntax_fit, paired_tasks, task

_WORDS = [
    "acorn",
    "briar",
    "cedar",
    "dragon",
    "ember",
    "fjord",
    "glen",
    "haze",
    "igloo",
    "jewel",
    "kernel",
    "leaf",
    "marlin",
    "net",
    "oak",
    "pebble",
    "quill",
    "reed",
    "seashell",
    "tulip",
    "urn",
    "vine",
    "wedge",
    "xylem",
    "yarn",
    "zebra",
]
_STUDIES = (
    "tone detection",
    "memory encoding",
    "button response",
    "category judgment",
    "visual tracking",
    "picture matching",
    "reading speed",
    "cue learning",
    "pattern recall",
    "tactile attention",
)
_BACKGROUND = (
    "For the {} experiment, ",
    "We collected these trials during {}. ",
    "These epochs come from a {} study. ",
    "My lab is studying {}. ",
    "I'm analyzing {} data. ",
)


def _other(i):
    a, b = 17 + i * 3, 4 + i % 13
    name = _WORDS[i % len(_WORDS)]
    match i % 8:
        case 0:
            return f"Return just the total number of books for {b} boxes of {a} books each.", str(a * b)
        case 1:
            return f"I had {a} tickets and gave away {b}. How many tickets are left? Number only.", str(a - b)
        case 2:
            return f"Capitalize each letter in '{name}'. Reply with that word alone.", name.upper()
        case 3:
            return f"Give just the last three letters of {name}.", name[-3:]
        case 4:
            return f"Which integer is smaller, {a} or {b}? Respond with the integer.", str(b)
        case 5:
            return (
                f"Give the arguments as JSON for shelf(label, count). Put {a} items on the shelf named {name}.",
                task.encode({"label": name, "count": a}),
            )
        case 6:
            return (
                f"Fill the arguments for tag(code: int, public: bool). Code {a}, keep it private. JSON object only.",
                task.encode({"code": a, "public": False}),
            )
        case _:
            return (
                f"Pair {a} with {b}. Output only a JSON array containing the two integer values, smaller first.",
                task.encode([b, a]),
            )


def examples():
    rng = Random(87145)
    # Drop whole quartets, uniformly over the 24-block task cycle.
    replaced = set(rng.sample(range(256), 32))
    index = 0
    for i, (split, spec, chat) in enumerate(paired_syntax_fit.examples()):
        if split != "train":
            yield split, spec, chat
            continue
        if i // 4 in replaced:
            q, a = _other(index)
            index += 1
            yield split, {"report": "other"}, [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
            continue
        if i % 4 == 0:
            background = rng.choice(_BACKGROUND).format(rng.choice(_STUDIES)) if rng.random() < 0.7 else ""
            labels = rng.sample(_WORDS, 2) if rng.random() < 0.5 else [spec["first"], spec["second"]]
            mapping = dict(zip((spec["first"], spec["second"]), labels, strict=True))
        prefix, question = chat[0]["content"].split("\n\n", 1)
        for old, new in mapping.items():
            question = question.replace(old, new)
        updated = spec | {key: mapping[spec[key]] for key in ("first", "second")}
        chat[0]["content"] = prefix + "\n\n" + background + question
        chat[1]["content"] = paired_tasks.gold(updated)
        yield split, updated, chat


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
