"""Small deterministic planning control. Inputs are request text and inspected condition map only."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import AnalysisPlan
from projects.eeg.transfer_study.report import prepare


def plan(text: str, mapping: dict[str, str] | None) -> AnalysisPlan | None:
    """Parse explicit channel, order, flag and duration cues. Reject unsupported forms."""
    goal = " ".join(text.casefold().split())
    labels = re.findall(r"\beyes[ _-](open|closed)\b", goal)
    if labels not in (["open", "closed"], ["closed", "open"]):
        return None
    conditions = ["eyes_" + label for label in labels]
    if not mapping or set(mapping.values()) != set(conditions):
        return None
    compact = re.sub(r"\beyes[ _-](open|closed)\b", "@", goal)
    reference_first = re.search(
        r"\b(?:from|start at) @|@ (?:as (?:the )?(?:baseline|reference|zero db)|in the denominator)"
        r"|former (?:as|is) (?:the )?(?:baseline|reference)|\bsubtract @ from @",
        compact,
    )
    target_first = re.search(
        r"@ (?:relative to|with respect to|referenced to|over|minus|vs\.?|versus) @"
        r"|\bnumerator (?:is )?@|higher power in @ than in @|@ and subtract|\blatter is (?:my |the )?reference",
        compact,
    )
    if bool(reference_first) == bool(target_first):
        return None
    if reference_first:
        conditions.reverse()
    channels = set(re.findall(r"\b[a-z]+\d+\b", goal))
    if channels == {"o1", "o2", "p3", "p4"}:
        roi = "posterior4"
    elif channels == {"o1", "o2"}:
        roi = "occipital2"
    else:
        return None
    matches = re.findall(r"\b(\d+) (?:clean )?(?:(?:two|2)-second )?(seconds|windows)\b", goal)
    if len(matches) != 1:
        return None
    amount, unit = matches[0]
    count, remainder = divmod(int(amount), 2 if unit == "seconds" else 1)
    if remainder or count not in (10, 20):
        return None
    flags = re.findall(r"\b(honor|apply|ignore|disregard) (?:acquisition |supplied )?flags\b", goal)
    if len(flags) != 1:
        return None
    return AnalysisPlan(
        protocol_id="alpha_welch_v0",
        roi_profile=roi,
        contrast=conditions,
        condition_map=mapping,
        minimum_count=count,
        apply_supplied_flags=flags[0] in ("honor", "apply"),
    )


def assess(root: Path) -> dict:
    """Score full plans. Unknown requests count as misses. No tool execution or answer credit."""
    public, identity, _, _, items, tasks, groups = prepare(root)
    correct, outcomes, pairs = {}, Counter(), Counter()
    for task, row in items.items():
        case = load_public_case(public, task)
        if case.goal != row["prompt"]:
            raise ValueError("Inconsistent prompt")
        pred = plan(case.goal, case.condition_map)
        correct[task] = pred == tasks[task]["plan"]
        outcomes["correct" if correct[task] else "unparsed" if pred is None else "incorrect"] += 1
    for group in groups:
        kind = group["pair_type"]
        pairs[kind] += int(all(correct[tid] for tid in group["tasks"]))
    return {
        "dataset_sha256": identity["dataset_sha256"],
        "requests": len(correct),
        "plan_outcomes": dict(outcomes),
        "pairs": len(groups),
        "both_correct": sum(pairs.values()),
        "both_correct_by_type": dict(pairs),
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(assess(Path(sys.argv[1])), indent=2) + "\n")
