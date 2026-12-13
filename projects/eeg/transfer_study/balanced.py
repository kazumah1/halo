"""Balanced transfer panel from previously unused participants. Select by QC alone."""

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from projects.eeg.transfer_study.real import build


def select(survey):
    groups = defaultdict(dict)
    for row in survey["conditions"]:
        if row["panel"] == "filtered" and row["subject"] > 24 and row["minimum"] == 10:
            for rate in ("native", "converted"):
                groups[row["subject"]][row["roi"], rate] = row[rate]["db"] is not None
    if len(groups) != 85 or any(len(x) != 4 for x in groups.values()):
        raise ValueError("Require both regions and rates on all 85 participants")
    selection = {}
    for valid in (True, False):
        group = sorted(
            (i for i, values in groups.items() if all(v == valid for v in values.values())),
            key=lambda i: sha256(f"transfer-v1/{i}".encode()).digest(),
        )
        if len(group) < 20 or (valid and len(group) != 20):
            raise ValueError("Coverage changed")
        for index, i in enumerate(group[:20]):
            selection[i] = (2 if index % 2 == 0 else 4, 10, index // 2 % 4, valid)
    return selection


if __name__ == "__main__":
    build(Path("balanced"), filtered=True, selection=select(json.loads(Path("coverage.json").read_bytes())))
