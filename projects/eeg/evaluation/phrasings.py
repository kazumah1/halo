"""Held-out goal phrasing families for alpha_compare: same plan, wording the training templates never use.

Each family states ROI, condition order, any non-default minimum and any flag instruction, so the plan stays
fully determined by the goal and the system prompt; only the surface form differs. Keep them out of training.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import AnalysisPlan, VerifierSpec

LABELS = {"eyes_closed": "closed-eyes rest", "eyes_open": "open-eyes rest"}
ROI_TEXT = {
    "channel_list": {"posterior4": "O1, O2, P3 and P4", "occipital2": "O1 and O2 only"},
    "difference": {"posterior4": "four parieto-occipital electrodes", "occipital2": "two occipital electrodes"},
    "question": {"posterior4": "posterior quartet O1/O2/P3/P4", "occipital2": "occipital pair O1/O2"},
}
SENTENCES = {
    "channel_list": "Over {roi}, how does alpha power during {first} compare with {second}? "
    "Report it in dB as {first} over {second}.",
    "difference": "Give the {first} minus {second} alpha-power difference in dB across the {roi}.",
    "question": "By how many dB does alpha during {first} exceed alpha during {second} over the {roi}?",
}
MINIMUM_TEXT = {10: "", 20: " Use a condition only if it has twenty or more clean two-second windows."}
FLAG_TEXT = {
    True: " Exclude anything the annotations mark as bad.",
    False: " Keep annotated channels and segments; treat the marks as unreliable.",
}
FAMILIES = tuple(SENTENCES)


def build_goal(family: str, plan: AnalysisPlan, has_flags: bool) -> str:
    """The family's goal for plan; the flag sentence appears only when the recording carries flags."""
    first, second = (LABELS[label] for label in plan.contrast)
    sentence = SENTENCES[family].format(roi=ROI_TEXT[family][plan.roi_profile], first=first, second=second)
    return sentence + MINIMUM_TEXT[plan.minimum_count] + (FLAG_TEXT[plan.apply_supplied_flags] if has_flags else "")


def write_phrased_set(public_root: Path, dataset: Path, family: str, output: Path) -> Path:
    """Copy every dataset case to OUTPUT/public with its goal rephrased; return OUTPUT/development.jsonl.

    Signals, metadata and verifier specs are unchanged, so the rows grade exactly as the originals.
    """
    lines = []
    for line in dataset.read_text().splitlines():
        row = json.loads(line)
        case = load_public_case(public_root, row["task_id"])
        plan = VerifierSpec.model_validate_json(row["verifier_spec"]).required_plan
        goal = build_goal(family, plan, bool(case.bad_channels or case.bad_spans))
        target = output / "public" / case.task_id
        shutil.copytree(public_root / case.task_id, target)
        (target / "case.json").write_text(case.model_copy(update={"goal": goal}).model_dump_json(indent=2) + "\n")
        lines.append(json.dumps({**row, "prompt": goal}))
    rows = output / "development.jsonl"
    rows.write_text("\n".join(lines) + "\n")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--family", required=True, choices=FAMILIES)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    write_phrased_set(args.public_root, args.dataset, args.family, args.output)
