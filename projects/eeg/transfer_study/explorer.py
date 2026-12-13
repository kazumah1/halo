"""Generate a self-contained local view from verified aggregate reports."""

import json
from pathlib import Path

from projects.eeg.transfer_study.replay import PANELS

DOC = Path(__file__).resolve().parents[3] / "agent-docs/eeg/transfer-study"


def render():
    data = {p: json.loads((DOC / f"results/{p}.json").read_bytes())["results"] for p in PANELS}
    coverage = json.loads((DOC / "coverage.json").read_bytes())["conditions"]
    qc = []
    for roi, label in [("occipital2", "O1, O2"), ("posterior4", "O1, O2, P3, P4")]:
        for n in [10, 20]:
            counts = [
                sum(
                    r["converted"]["db"] is not None
                    for r in coverage
                    if r["panel"] == p and r["minimum"] == n and r["roi"] == roi
                )
                for p in ("real", "filtered")
            ]
            qc.append([label, n, *counts])
    text = json.dumps(dict(data, qc=qc), separators=(",", ":")).replace("<", r"\u003c")
    return (DOC / "explorer.template.html").read_text().replace("__STUDY__", text)


if __name__ == "__main__":
    (DOC / "explorer.html").write_text(render())
