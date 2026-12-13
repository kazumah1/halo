"""Verify native archives, then contrast strict submission with JSON-aware clients."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from projects.eeg.contracts.spectral_tools import SYSTEM_PROMPTS
from projects.eeg.evaluation.checklist import CHECKLIST_META_KEY, checklist_provenance, locked_checklist_prompt
from projects.eeg.evaluation.pair_transfer import compare, lineage_difference, read_archive
from projects.eeg.evaluation.text_recovery import score
from projects.eeg.halo.fixed_adapter import RECEIPT, SEEDS, study_arms, validate
from projects.eeg.halo.pilot_comparison import CHECKLIST_ARMS, read_native_arm
from projects.eeg.halo.serving_provenance import SAMPLING_SEED_KEY, checkpoint_provenance

POLICIES = ("native", "native_direct", "verbatim_direct", "context_direct", "verbatim_fallback", "context_fallback")


def settings(metadata, arm, seed):
    meta = metadata.copy()
    env = meta["env_kwargs"].copy()
    checklist = arm in CHECKLIST_ARMS
    prompt = locked_checklist_prompt("v4") if checklist else SYSTEM_PROMPTS["v4"]
    if meta.pop("system_prompt", None) != prompt or meta.pop(SAMPLING_SEED_KEY, None) != seed:
        raise ValueError("Unexpected system prompt or sampling seed")
    if checklist:
        if (
            meta.pop(CHECKLIST_META_KEY, None) != checklist_provenance()
            or env.pop("checklist_control", None) is not True
        ):
            raise ValueError("Unverified checklist")
    elif CHECKLIST_META_KEY in meta or "checklist_control" in env:
        raise ValueError("Unexpected checklist")
    return meta | {"env_kwargs": env}


def client_scores(cohort, items, tasks, arms):
    members = defaultdict(list)
    strata = {}
    for tid, task in tasks.items():
        members[task["lineage"]].append(tid)
        strata[task["lineage"]] = task["pair_type"]
    if any(len(ids) != 2 for ids in members.values()):
        raise ValueError("Each recording must have two requests")
    trials = {
        (seed, line): {"recording": i, "relation": strata[line], "seed": seed, "solved": {}}
        for seed in SEEDS
        for i, line in enumerate(sorted(members), 1)
    }
    results, counts = {}, {}
    for arm, payloads in arms.items():
        totals = Counter()
        counts[arm] = {key: Counter() for key in POLICIES}
        for seed, payload in zip(SEEDS, payloads, strict=True):
            _, rows = read_archive(payload)
            if Counter(row["id"] for row in rows) != Counter(list(items)):
                raise ValueError("Incomplete client replay")
            scored = {r["id"]: score(cohort / "public", items[r["id"]], r) for r in rows}
            for values in scored.values():
                totals.update(values)
            for key, pairs in counts[arm].items():
                for lineage, ids in members.items():
                    passed = all(scored[i][key] for i in ids)
                    pairs[lineage] += int(passed)
                    solved = trials[seed, lineage]["solved"].setdefault(arm, [])
                    if passed:
                        solved.append(key)
        results[arm] = {"episodes": dict(totals), "pairs": {k: sum(v.values()) for k, v in counts[arm].items()}}

    def contrast(candidate, arm, *, matched=False):
        comparisons = {}
        for policy in POLICIES:
            selected = policy if matched else "native"
            changes = {k: (counts[candidate][selected][k] - counts[arm][policy][k]) / len(SEEDS) for k in members}
            comparisons[policy] = lineage_difference(changes, strata)
        return comparisons

    report = {"counts": results}
    for candidate in ("trained", "trained_checklist"):
        if candidate in arms:
            report[f"native_{candidate}_minus_client_pairs"] = {
                arm: contrast(candidate, arm) for arm in arms if arm != candidate and arm != "trained_checklist"
            }
    if "trained_checklist" in arms:
        report["pair_trials"] = list(trials.values())
        # Compare weights without changing the client on either side.
        report["matched_client_trained_minus_base"] = {
            "ordinary": contrast("trained", "base", matched=True),
            "checklist": contrast("trained_checklist", "checklist", matched=True),
        }
    return report


def report(cohort, freeze_file, pairs, bundle, archives, cross_prompts=False):
    freeze, identity, receipt, tasks = validate(cohort, freeze_file, pairs, bundle)
    encoded = (cohort / "trusted/development.jsonl").read_bytes()
    items = {row["task_id"]: row for row in map(json.loads, encoded.splitlines())}
    provenance = checkpoint_provenance(receipt, RECEIPT, "eeg-base")
    arms = {name: [] for name in study_arms(cross_prompts)}
    reference = None
    for seed in SEEDS:
        directory = archives / str(seed)
        for arm in arms:
            meta, _, digests = read_native_arm(directory, freeze, encoded, provenance, arm)
            current = settings(meta, arm, seed)
            if reference is None:
                reference = current
            if reference != current:
                raise ValueError("Unmatched model settings")
            raw = (directory / f"{arm}-trajectories.jsonl").read_bytes()
            if sha256(raw).hexdigest() != digests["trajectories_sha256"]:
                raise ValueError("Archive changed during scoring")
            arms[arm].append(raw)
    comparison = compare(arms, tasks)
    if any(c["status"] != "complete" for c in comparison["comparisons"].values()):
        raise ValueError("Incomplete comparison")
    clients = client_scores(cohort, items, tasks, arms)
    for arm, result in comparison["arms"].items():
        counts = clients["counts"][arm]
        for key, metric in (("native", "success"), ("native_direct", "success_without_nudge")):
            if counts["pairs"][key] != sum(r[metric] for r in result["pairs"]) or (
                counts["episodes"][key] != result["episodes"][metric]
            ):
                raise ValueError("Native grades differ across analyses")
    return {
        "training_seed": receipt["seed"],
        "step": receipt["step"],
        "receipt_sha256": RECEIPT,
        "cohort": identity,
        "pairs_sha256": sha256(pairs.read_bytes()).hexdigest(),
        "comparison": comparison,
        "clients": clients,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "freeze", "pairs", "bundle", "archives"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cross-prompts", action="store_true")
    args = parser.parse_args()
    result = report(args.cohort, args.freeze, args.pairs, args.bundle, args.archives, args.cross_prompts)
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
