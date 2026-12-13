"""Post hoc JSON client replay of the locked 72-recording holdout. Outputs only aggregate statistics."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

from projects.eeg.evaluation.pair_transfer import audit_pairs, compare, load_cohort
from projects.eeg.halo.bundle import verify_pilot_bundle
from projects.eeg.halo.fixed_report import client_scores
from projects.eeg.halo.release_eval import EVIDENCE

SOURCE = "0c6ef69ca2adfe8d7c00c28ca014b09753817177758ac036180629d0be8698da"
PAIRS = "5d02168d79f5599096198ee9f86ab79770f11e0c43a70b5f98dca4481aba4dae"


def checked(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Input differs from the original holdout")
    return data


def replay(cohort, pairs, archives):
    original = json.loads(checked(EVIDENCE / "holdout-report.json", SOURCE))
    trusted = cohort / "trusted"
    if verify_pilot_bundle(cohort, trusted / "freeze.json", split="blind_test") != original["cohort"]:
        raise ValueError("Wrong holdout cohort")
    data = checked(trusted / "blind_test.jsonl", original["cohort"]["dataset_sha256"])
    tasks = load_cohort(cohort / "public", data, json.loads(checked(pairs, PAIRS)))
    if audit_pairs(tasks) != original["pair_audit"]:
        raise ValueError("Recording relations differ from the study")
    arms = {arm: [] for arm in ("base", "checklist", "trained")}
    for rep in original["repetitions"]:
        folder = archives / f"rep-{rep['training_seed']}"
        for arm, files in arms.items():
            digest = rep["arms"][arm]["digests"]["trajectories_sha256"]
            files.append(checked(folder / f"{arm}-trajectories.jsonl", digest))
    if compare(arms, tasks)["arms"] != original["comparison"]["arms"]:
        raise ValueError("Native outcomes differ from the archived study")
    items = {row["task_id"]: row for row in map(json.loads, data.splitlines())}
    clients = client_scores(cohort, items, tasks, arms)
    for arm, counts in clients["counts"].items():
        ref = original["comparison"]["arms"][arm]
        for policy, metric in (("native", "success"), ("native_direct", "success_without_nudge")):
            if counts["pairs"][policy] != sum(r[metric] for r in ref["pairs"]) or (
                counts["episodes"][policy] != ref["episodes"][metric]
            ):
                raise ValueError("Client audit changed native grades")
    return {"post_hoc": True, "source_sha256": SOURCE, "pairs_sha256": PAIRS, **clients}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("cohort", "pairs", "archives"):
        parser.add_argument("--" + argument, type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(replay(args.cohort, args.pairs, args.archives), indent=2, sort_keys=True) + "\n")
