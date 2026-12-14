"""Regenerate the unified training, validation and evaluation inputs in a new directory."""

import argparse
import json
from pathlib import Path

from projects.eeg.lab import task, unified_fit, unified_panel


def _write(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(task.encode(row) + "\n")


def export(output: Path):
    examples = list(unified_fit.examples())
    requests = unified_panel.requests()
    if task.fingerprint(examples) != json.loads(unified_fit.LOCK.read_bytes())["examples"]:
        raise ValueError("Training or validation examples differ from the locked study")
    if task.fingerprint(requests) != json.loads(unified_panel.LOCK.read_bytes())["requests"]:
        raise ValueError("Evaluation requests differ from the locked study")

    output.mkdir(parents=True)
    for split, name in (("train", "train"), ("test", "validation")):
        rows = (
            {"id": f"{name}-{i}", "messages": messages, "spec": spec}
            for i, (part, spec, messages) in enumerate(examples)
            if part == split
        )
        _write(output / f"{name}.jsonl", rows)
    _write(output / "requests.jsonl", ({"key": key, "request": body} for key, body in requests))
    (output / "fresh_instructions.json").write_bytes(unified_panel.VOICE.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
