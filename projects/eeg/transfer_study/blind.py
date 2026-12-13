"""Prospective wording challenge on new paired alpha recordings. No access to a model."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

from projects.eeg.contracts.records import AnalysisPlan
from projects.eeg.data.alpha_transfer import build_development
from projects.eeg.data.leakage import find_public_leaks
from projects.eeg.evaluation.pair_transfer import pair_findings
from projects.eeg.halo.bundle import build_pilot_bundle
from projects.eeg.halo.freeze import freeze_development
from projects.eeg.transfer_study.report import prepare

SEED = 18351973
DIRECTIONS = (
    "With {b} as baseline, how much does alpha power change in {a}, in dB?",
    "Please quantify the alpha difference in dB from {b} to {a}.",
    "In the alpha power ratio, put {b} in the denominator and {a} on top. Report in dB.",
    "I'd like the alpha contrast for {a} referenced to {b}, on a dB scale.",
    "Start at {b}. What is the signed dB shift in alpha power on switching to {a}?",
    "Report alpha power for {a} relative to {b} in dB.",
    "Use {b} as the reference condition when estimating the alpha response in {a}. Give dB.",
    "For the alpha comparison, a positive dB value should mean higher power in {a} than in {b}.",
    "Take the log power in dB for {a} and subtract the corresponding value for {b} in the alpha band.",
    "Estimate the alpha power contrast in dB between {b} and {a}, using the former as baseline.",
    "I need alpha in dB for {a} over {b}.",
    "What happens to alpha power going from {b} to {a}? I'd like the change in dB.",
    "The numerator is {a}, the denominator {b}. Compute the alpha ratio in dB.",
    "Treat {b} as zero dB and find the alpha level for {a} relative to that.",
    "Report the signed alpha contrast in dB, {a} minus {b}.",
    "Use the dB scale to compare alpha across {a} and {b}. The latter is my reference.",
)


def phrase(plan: AnalysisPlan, kind: str, index: int, member: int) -> str:
    # Vary only the direction for reversal pairs and only the eligibility rule for threshold pairs.
    style = {"reversed": index, "count_threshold": index + 8, "invariant": (index + 3) % 8 + 8 * member}[kind]
    first, second = [label.replace("_", " ") for label in plan.contrast]
    request = DIRECTIONS[style].format(a=first, b=second)
    site = "O1 and O2 only" if plan.roi_profile == "occipital2" else "the O1, O2, P3, P4 group"
    qc = "Honor acquisition flags" if plan.apply_supplied_flags else "Disregard acquisition flags"
    duration = f"{2 * plan.minimum_count} seconds"
    windows = f"{plan.minimum_count} two-second windows"
    if kind == "count_threshold" and index % 2 == 0:
        # Keep the numeral fixed, so a rule looking only for 20 cannot solve the pair.
        amount = duration if plan.minimum_count == 10 else windows
    else:
        amount = (duration, windows)[style // 8] if kind == "invariant" else (duration, windows)[(index // 2) % 2]
    quality = f"{qc}. Require at least {amount} of clean data in each condition."
    if kind == "invariant":
        quality = f"{qc}. Both conditions must contribute at least {amount} of clean EEG."
    if style % 2:
        return f"Restrict this analysis to {site}. {quality} {request}"
    return f"{request} Use {site}. {quality}"


def write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")


def build(root: Path, seed: int):
    root.mkdir(mode=0o700, parents=True)
    data, frozen, pilot = (root / key for key in ("data", "frozen", "pilot"))
    key = sha256(f"wording-challenge-v1:{seed}".encode()).digest()
    manifest = build_development(key, data, per_type=8, against=[])
    pair_path = data / "trusted/pairs.json"
    groups = json.loads(pair_path.read_bytes())
    tasks = {t["task_id"]: t for t in manifest["tasks"]}
    for group in groups["pairs"]:
        group["lineage"] = f"wording-{seed}-" + group["lineage"]
        index = int(group["lineage"].split("-")[-1]) - 1
        for member, task_id in enumerate(group["tasks"]):
            case_path = data / "public" / task_id / "case.json"
            case = json.loads(case_path.read_bytes())
            provenance = data / "private/provenance" / f"{task_id}.json"
            record = json.loads(provenance.read_bytes())
            plan = AnalysisPlan.model_validate(record["case_spec"]["plan"])
            case["goal"] = phrase(plan, group["pair_type"], index, member)
            tasks[task_id]["lineage_id"] = group["lineage"]
            # Preserve the original generator spec and its hash for exact signal regeneration.
            record["wording_challenge"] = {"seed": seed, "lineage": group["lineage"], "goal": case["goal"]}
            write(provenance, record)
            write(case_path, case)
    write(pair_path, groups)
    write(data / "private/manifest.json", manifest)
    if issues := find_public_leaks(data / "public", data / "private/provenance"):
        raise ValueError(issues)
    freeze_development(data, frozen, minimum_cases=48, contract_version="v4")
    build_pilot_bundle(data, frozen, pilot)
    _, identity, _, _, items, cases, groups = prepare(root)
    if len({item["prompt"] for item in items.values()}) != 48:
        raise ValueError("Duplicate prompts")
    for group in groups:
        left, right = group["tasks"]
        if items[left]["prompt"] == items[right]["prompt"]:
            raise ValueError("Duplicate member")
        if findings := pair_findings((cases[left], cases[right]), group["pair_type"]):
            raise ValueError(findings)
    lock = {
        "seed": seed,
        "identity": identity,
        "pairs_sha256": sha256(pair_path.read_bytes()).hexdigest(),
        "generator_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    write(root / "wording.json", lock)
    return lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    opts = parser.parse_args()
    sys.stdout.write(json.dumps(build(opts.root, opts.seed), indent=2) + "\n")
