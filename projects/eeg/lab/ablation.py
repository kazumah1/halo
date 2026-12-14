"""Paired training control removing insufficient-count targets, with validation unchanged."""

import argparse
from pathlib import Path

from projects.eeg.lab import synthesis
from projects.eeg.lab.task import encode, messages, solve


def examples():
    """Raise only failing requested cells to the inclusive minimum, then recalculate the answer."""
    for split, case, chat in synthesis.examples():
        if split == "train" and (failed := solve(case["rows"], case)["failed"]):
            rows = [row | {"n": case["minimum"]} if i in failed else row for i, row in enumerate(case["rows"], 1)]
            case = case | {"rows": rows}
            chat = [chat[0], messages(case)[1], {"role": "assistant", "content": encode(solve(rows, case))}]
        yield split, case, chat


def export(root: Path):
    synthesis.export(root, source=examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    export(parser.parse_args().root)
