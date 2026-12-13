"""Generate a new wording-challenge cohort and check isolation before inference."""

import json
import sys
from contextlib import chdir
from pathlib import Path

from projects.eeg.transfer_study import blind, isolation


def build(kit: Path, seed: int) -> None:
    if seed == blind.SEED or seed < 0:
        raise ValueError("Choose a fresh nonnegative seed different from the published wording challenge")
    root = kit / "cohorts/blind"
    blind.build(root, seed)
    with chdir(kit):
        report = isolation.check(root)
    new = [json.loads(p.read_bytes()) for p in (root / "pilot/public").glob("*/case.json")]
    for prior in root.parent.iterdir():
        if prior == root:
            continue
        known = [json.loads(p.read_bytes()) for p in (prior / "pilot/public").glob("*/case.json")]
        for key in ("input_digest", "task_id"):
            if {item[key] for item in known} & {item[key] for item in new}:
                raise ValueError(f"Fresh items overlap {prior.name} by {key}")
    (root / "isolation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(strict=True), int(sys.argv[2]))
