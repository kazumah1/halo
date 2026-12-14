"""Verify the paired archive and rescore inside the offline image, without GPU or Hub access."""

import argparse
import json
import sys
import tarfile
import tempfile
from hashlib import file_digest
from pathlib import Path

from projects.eeg.lab import (
    paired_context,
    paired_joint,
    paired_language,
    paired_motor,
    paired_oddball,
    paired_score,
    paired_syntax,
    paired_transfer,
    task,
)

DOC = Path(__file__).resolve().parents[3] / "agent-docs/eeg/ministral"
ARMS = ("previous", "balanced", "bare")


def answers(archive, root):
    expected = (DOC / "paired.sha256").read_text().splitlines()[0].split()
    with archive.open("rb") as stream:
        if expected != [file_digest(stream, "sha256").hexdigest(), "paired-data.tar.gz"]:
            raise ValueError("Unexpected data archive")
    with tarfile.open(archive, "r:gz") as source:
        if any(not m.isfile() for m in source):
            raise ValueError("Expected regular files")
        source.extractall(root, filter="data")


def replay(archive, motor=None, erp=None):
    for study in (paired_language, paired_transfer, paired_oddball, paired_syntax, paired_context, paired_joint):
        if study.freeze() != json.loads(study.LOCK.read_bytes()):
            raise ValueError("Study changed")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        answers(archive, root)
        panels = {}
        language = {}
        transfer = {}
        oddball = {}
        if motor:
            table = paired_motor.rows(motor)
        if erp:
            epochs = root / "epochs.json"
            oddball["conversion"] = paired_oddball.convert(erp, epochs)
        for arm in ARMS:
            previous = arm == "previous"
            panels[arm] = paired_score.grade(root / arm / "results/answers.jsonl", previous)
            if panels[arm] != json.loads((root / f"{arm}.json").read_bytes()):
                raise ValueError(f"Score changed for {arm}")
            language[arm] = paired_language.score(root / "language" / f"{arm}.jsonl", previous)
        for arm in (*ARMS, "syntax", "context"):
            previous = arm == "previous"
            if motor:
                transfer[arm] = paired_transfer.score(root / "transfer" / arm / "results", table)
            if erp:
                oddball[arm] = paired_oddball.score(root / "oddball" / f"{arm}.jsonl", epochs, previous)
        return {
            "primary": paired_score.summarize(panels),
            "syntax": paired_syntax.score(root / "syntax"),
            "context": paired_context.score(root / "context"),
            "joint": paired_joint.score(root / "joint"),
            "language": language,
            "transfer": transfer,
            "oddball": oddball,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--motor", type=Path)
    parser.add_argument("--erp", type=Path)
    args = parser.parse_args()
    sys.stdout.write(task.encode(replay(args.archive, args.motor, args.erp)) + "\n")
