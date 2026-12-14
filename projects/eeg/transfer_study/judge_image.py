"""Run the planning study inside Halo with the host vLLM server on loopback."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path

from projects.eeg.halo.node_score import verify_inputs
from projects.eeg.halo.served_release_eval import mount_cohort, serving_bundle
from projects.eeg.transfer_study import measure, report
from projects.eeg.transfer_study.receipts import CANDIDATE, ORIGINAL
from projects.eeg.transfer_study.replay import panel_spec, verify_panel


def run(kit: Path, mode: str, results: Path, panel: str, candidate: str = CANDIDATE) -> None:
    root = kit / "cohorts" / panel
    verify_panel(root, panel_spec(root))
    freeze = root / "frozen/freeze.json"
    archives = (kit if mode == "audit" else results) / "archives" / panel
    with ExitStack() as stack:
        for label, digest in (("original", ORIGINAL), ("candidate", candidate)):
            source = kit / label / "serving"
            verify_inputs(root / "pilot", freeze, source, digest)
            if mode != "audit":
                target = Path("/locked") / label / "serving"
                target.parent.mkdir(parents=True, exist_ok=True)
                stack.enter_context(serving_bundle(source, target, digest))
        if mode != "audit":
            pilot = stack.enter_context(mount_cohort(root / "pilot"))
            archives.mkdir(parents=True)
            url = "http://127.0.0.1:8000/v1" if mode == "run" else None
            measure.run(panel, archives, url, ORIGINAL, candidate, pilot=pilot, freeze_path=freeze)
            if mode == "check":
                return
    results.mkdir(exist_ok=True)
    data = report.assess(root, archives, candidate_receipt=candidate)
    with (results / f"{panel}.json").open("x") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), *sys.argv[4:])
