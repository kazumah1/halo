"""Reconcile saved Halo grades with tool calls and bootstrap over recordings."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from projects.eeg.contracts.records import VerifierSpec
from projects.eeg.evaluation.pair_transfer import decision_record, lineage_difference, load_cohort
from projects.eeg.evaluation.text_recovery import score
from projects.eeg.evaluation.trajectory_audit import episode_record
from projects.eeg.halo.bundle import verify_pilot_bundle
from projects.eeg.halo.native_artifacts import verify_native_artifacts
from projects.eeg.transfer_study.receipts import CANDIDATE, ORIGINAL

SEEDS = (1042, 1043, 1044)
METRICS = [
    "native",
    "native_direct",
    "verbatim_direct",
    "verbatim_fallback",
    "context_direct",
    "context_fallback",
    "correct_plan_committed",
    "correct_decision_reached",
]


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return sha256(data).hexdigest()


def validate_arm(folder, arm, seed, receipt, identity, freeze, encoded):
    payload = (folder / f"{arm}-trajectories.jsonl").read_bytes()
    raw = (folder / f"{arm}-results.json").read_bytes()
    record = read(folder / f"{arm}-score.json")
    proof = record["serving_checkpoint"]
    expected_alias = "eeg-base" if arm in ("base", "checklist") else "eeg-sft-" + receipt
    if (
        record["cohort"] != identity
        or record["sampling_seed"] != seed
        or proof["checkpoint_receipt_sha256"] != receipt
    ):
        raise ValueError("Wrong data, seed or checkpoint")
    hashes = {"results_sha256": digest(raw), "trajectories_sha256": digest(payload)}
    if hashes != record["scores"][arm]["archive_sha256"]:
        raise ValueError("Archive digest changed")
    verify_native_artifacts(freeze, encoded, json.loads(raw), payload, checklist_control="checklist" in arm)
    meta, *rows = map(json.loads, payload.splitlines())
    if (
        meta.pop("eeg_sampling_seed") != seed
        or meta.pop("eeg_serving_checkpoint") != proof
        or meta.pop("model") != expected_alias
        or meta["rollout"].pop("model_name") != expected_alias
    ):
        raise ValueError("Unmatched settings")
    if any(r["generation_error"] is not None or type(r["success"]) is not bool for r in rows):
        raise ValueError("Missing generations")
    if sum(r["success"] for r in rows) != record["scores"][arm]["success"]["count"]:
        raise ValueError("Grade mismatch")
    return meta, rows, hashes


def prepare(root):
    pilot = root / "pilot"
    frozen = root / "frozen/freeze.json"
    identity = verify_pilot_bundle(pilot, frozen)
    encoded = (pilot / "trusted/development.jsonl").read_bytes()
    manifest = read(root / "data/trusted/pairs.json")
    public = pilot / "public"
    pairs = manifest["pairs"]
    size = 40 if root.name == "balanced" else 24
    if len(pairs) != size or len({p["lineage"] for p in pairs}) != size:
        raise ValueError("Incomplete cohort")
    # Both real requests are opposite directions. Only use this mapping to load the reference outcomes.
    copy = deepcopy(manifest)
    for pair in copy["pairs"]:
        if pair["pair_type"] == "real":
            pair["pair_type"] = "reversed"
    tasks = load_cohort(public, encoded, copy)
    if len(tasks) != size * 2 or len({v["recording"] for v in tasks.values()}) != size:
        raise ValueError("Unexpected recording count")
    for pair in pairs:
        a, b = [tasks[t] for t in pair["tasks"]]
        if a["recording"] != b["recording"] or (
            pair["pair_type"] == "real" and a["plan"].contrast != b["plan"].contrast[::-1]
        ):
            raise ValueError("Incorrect pairing")
    items = {r["task_id"]: r for r in map(json.loads, encoded.splitlines())}
    return public, identity, read(frozen), encoded, items, tasks, pairs


def assess(
    root,
    archives,
    models=("base", "original", "candidate"),
    flat=False,
    *,
    replica_receipt=None,
    controls=None,
    candidate_receipt=CANDIDATE,
):
    public, identity, freeze, encoded, items, tasks, pairs = prepare(root)
    strata = {p["lineage"]: p["pair_type"] for p in pairs}
    if root.name == "balanced":
        strata = {p["lineage"]: ("answer" if tasks[p["tasks"][0]]["expected"] is None else "abstain") for p in pairs}
        if Counter(strata.values()) != {"answer": 20, "abstain": 20}:
            raise ValueError("Panel is not balanced")
    settings = {}
    results = {}
    for model in models:
        receipt = (replica_receipt or candidate_receipt) if model == "candidate" else ORIGINAL
        for prompt in (
            ["checklist"]
            if root.name in ("filtered", "balanced", "blind", "lemon") or replica_receipt
            else ["checklist", "ordinary"]
        ):
            name = f"{model}_{prompt}"
            arm = (
                ("checklist" if model == "base" else "trained_checklist")
                if prompt == "checklist"
                else ("base" if model == "base" else "trained")
            )
            totals = Counter()
            trials = []
            hashes = []
            for seed in SEEDS:
                source = controls if controls is not None and model != "candidate" else archives
                folder = source / str(seed)
                if not flat:
                    folder = folder / model
                meta, rows, proof = validate_arm(folder, arm, seed, receipt, identity, freeze, encoded)
                if settings.setdefault(prompt, meta) != meta:
                    raise ValueError("Settings changed between models")
                hashes.append(proof)
                values = {}
                for row in rows:
                    tid = row["id"]
                    v = VerifierSpec.model_validate_json(items[tid]["verifier_spec"])
                    rec = episode_record(row, v, "v4")
                    outcome = decision_record(row, tasks[tid])
                    if outcome["infrastructure_loss"]:
                        raise ValueError(tid)
                    client = score(public, items[tid], row)
                    if (
                        client["native"] != outcome["success"]
                        or client["native_direct"] != outcome["success_without_nudge"]
                    ):
                        raise ValueError("Native client mismatch")
                    values[tid] = client | outcome
                    for key in METRICS + [
                        "submission_recorded",
                        "truncated",
                        "false_abstention",
                        "wrong_direction_submitted",
                        "reminders",
                    ]:
                        totals[key] += int(values[tid][key])
                    totals["no_accepted_plan"] += int(rec["accepted_plan_correct"] is None)
                    totals["incorrect_plan"] += int(rec["accepted_plan_correct"] is False)
                    totals["incorrect_minimum"] += int(bool(rec["accepted_minimum_error"]))
                    totals["incorrect_plan_grade"] += int(rec["grade_reason"] == "incorrect_plan")
                    totals.update("attempt_error_" + field for field in rec["plan_field_errors"])
                    category = "answer" if tasks[tid]["expected"] is None else "abstain"
                    totals[category + "_cases"] += 1
                    totals[category + "_success"] += int(row["success"])
                    for metric in METRICS[1:]:
                        totals[category + "_" + metric] += int(values[tid][metric])
                for pair in pairs:
                    trials.append(
                        dict(
                            seed=seed,
                            recording=pair["lineage"],
                            relation=pair["pair_type"],
                            numerical_requests=sum(tasks[t]["expected"] is None for t in pair["tasks"]),
                            **{k: all(values[t][k] for t in pair["tasks"]) for k in METRICS},
                        )
                    )
            if totals["no_accepted_plan"] + totals["incorrect_plan"] + totals["correct_plan_committed"] != len(
                tasks
            ) * len(SEEDS):
                raise ValueError("Plan classification inconsistent")
            results[name] = {
                "episodes": dict(totals),
                "pairs": {k: sum(t[k] for t in trials) for k in METRICS},
                "trials": trials,
                "archives": hashes,
            }

    def delta(left, right, k="native", other=None):
        counts = Counter()
        for a, b in zip(results[left]["trials"], results[right]["trials"], strict=True):
            if (a["recording"], a["seed"]) != (b["recording"], b["seed"]):
                raise ValueError("Unpaired")
            counts[a["recording"]] += int(a[k]) - int(b[other or k])
        effect = lineage_difference({k: v / len(SEEDS) for k, v in counts.items()}, strata, draws=10000)
        if root.name == "balanced":
            effect["bootstrap"]["strata"] = "reference outcome"
        elif root.name not in ("synthetic", "blind"):
            effect["bootstrap"]["strata"] = "all participants"
        return effect

    contrasts = {}
    for prompt in settings:
        if "candidate" in models:
            for key in METRICS:
                contrasts[prompt + "_" + key] = delta("candidate_" + prompt, "original_" + prompt, key)
            contrasts[prompt + "_vs_base"] = delta("candidate_" + prompt, "base_" + prompt)
            contrasts[prompt + "_vs_base_client"] = delta(
                "candidate_" + prompt, "base_" + prompt, other="verbatim_direct"
            )
            for policy in ("verbatim_direct", "verbatim_fallback", "context_direct", "context_fallback"):
                contrasts[prompt + "_native_vs_checklist_" + policy] = delta(
                    "candidate_" + prompt, "base_checklist", other=policy
                )
                contrasts[prompt + "_same_" + policy] = delta("candidate_" + prompt, "base_" + prompt, policy)
        contrasts[prompt + "_original_vs_base"] = delta("original_" + prompt, "base_" + prompt)
        contrasts[prompt + "_original_vs_base_client"] = delta(
            "original_" + prompt, "base_" + prompt, other="verbatim_direct"
        )
    return {"identity": identity, "results": results, "contrasts": contrasts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archives", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("replica_receipt", nargs="?")
    parser.add_argument("--candidate-receipt", default=CANDIDATE)
    args = parser.parse_args()
    result = assess(
        args.root, args.archives, replica_receipt=args.replica_receipt, candidate_receipt=args.candidate_receipt
    )
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True)
