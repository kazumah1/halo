"""Compare the two parity fits on identical requests, clustered by recording."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from projects.eeg.contracts.records import VerifierSpec
from projects.eeg.evaluation import text_recovery
from projects.eeg.evaluation.pair_transfer import decision_record, lineage_difference
from projects.eeg.evaluation.trajectory_audit import episode_record
from projects.eeg.transfer_study import composition, parity, report

FITS = ("even", "odd")
PAIRED = ("native", "verbatim_direct", "correct_plan_committed", "correct_decision_reached")


def _episode(public, item, task, row):
    outcome = decision_record(row, task)
    if outcome["infrastructure_loss"]:
        raise ValueError(f"Infrastructure failure on {row['id']}")
    client = text_recovery.score(public, item, row)
    audit = episode_record(row, VerifierSpec.model_validate_json(item["verifier_spec"]), "v4")
    if (
        client["native"] != outcome["success"]
        or client["native_direct"] != outcome["success_without_nudge"]
        or bool(audit["accepted_plan_correct"]) != outcome["correct_plan_committed"]
    ):
        raise ValueError(f"Inconsistent trajectory on {row['id']}")
    return {
        **{k: client[k] for k in ("native", "native_direct", "verbatim_direct", "verbatim_fallback", "reminders")},
        **{
            k: outcome[k]
            for k in (
                "correct_plan_committed",
                "correct_decision_reached",
                "submission_recorded",
                "false_abstention",
                "wrong_direction_submitted",
                "truncated",
            )
        },
        "no_accepted_plan": audit["accepted_plan_correct"] is None,
        "incorrect_plan": audit["accepted_plan_correct"] is False,
        "incorrect_minimum": bool(audit["accepted_minimum_error"]),
        **{
            "attempt_error_" + field: field in audit["plan_field_errors"]
            for field in ("contrast", "roi_profile", "apply_supplied_flags", "condition_map")
        },
    }


def _count(records):
    totals = Counter()
    for row in records:
        totals.update({k: int(v) for k, v in row.items()})
        totals["n"] += 1
    return dict(totals)


def assess(root, archives, even, odd, *, plain=False):
    if even == odd or not all(re.fullmatch("[0-9a-f]{64}", s) for s in (even, odd)):
        raise ValueError("Expected distinct even and odd receipt digests")
    public, identity, freeze, encoded, items, tasks, pairs = composition.prepare(root)
    folds = {t: parity.fold(v["plan"].model_dump()) for t, v in tasks.items()}
    if (root / "parity.json").exists() and report.read(root / "parity.json") != folds:
        raise ValueError("Parity mapping disagrees with frozen plans")
    if len(pairs) != 16 or any({folds[t] for t in p["tasks"]} != {0, 1} for p in pairs):
        raise ValueError("Expected both folds per recording")
    receipts = {"base": even, "even": even, "odd": odd}
    models = {name: {} for name in receipts}
    hashes = {}
    settings = None
    for seed in report.SEEDS:
        hashes[seed] = {}
        for model, receipt in receipts.items():
            arm = "checklist" if model == "base" else "trained_checklist"
            if plain:
                arm = "base" if model == "base" else "trained"
            folder = archives / str(seed) / model
            meta, rows, hashes[seed][model] = report.validate_arm(
                folder, arm, seed, receipt, identity, freeze, encoded
            )
            if settings is None:
                settings = meta
            if settings != meta or len(rows) != len(tasks) or {r["id"] for r in rows} != tasks.keys():
                raise ValueError("Unmatched settings or tasks")
            for row in rows:
                t = row["id"]
                models[model][seed, t] = _episode(public, items[t], tasks[t], row)

    arms = dict(models)
    for name, flip in (("familiar", 0), ("held", 1)):
        arms[name] = {(s, t): models[FITS[folds[t] ^ flip]][s, t] for s, t in models["base"]}

    def difference(other, metric="native", target="native"):
        scores = {}
        for p in pairs:
            scores[p["lineage"]] = sum(
                int(arms["held"][s, t][target]) - int(arms[other][s, t][metric])
                for s in report.SEEDS
                for t in p["tasks"]
            ) / (2 * len(report.SEEDS))
        return lineage_difference(scores, dict.fromkeys(scores, "reversed"), draws=10000)

    by_model = {}
    for model, values in models.items():
        pair_rows = [
            {k: all(values[s, t][k] for t in p["tasks"]) for k in PAIRED} for s in report.SEEDS for p in pairs
        ]
        by_model[model] = {"pairs": _count(pair_rows)}
        if model in FITS:
            for name, flip in (("familiar", 0), ("held", 1)):
                by_model[model][name] = _count(v for (_, t), v in values.items() if FITS[folds[t] ^ flip] == model)
    return {
        "identity": identity,
        "receipts": receipts,
        "episodes": {name: _count(rows.values()) for name, rows in arms.items()},
        "by_model": by_model,
        "by_seed": {s: {name: _count(rows[s, t] for t in tasks) for name, rows in arms.items()} for s in report.SEEDS},
        "contrasts": {
            "held_minus_familiar": difference("familiar"),
            "held_minus_base": difference("base"),
            "held_minus_base_verbatim_direct": difference("base", "verbatim_direct"),
            "held_minus_base_verbatim_fallback": difference("base", "verbatim_fallback"),
            "held_minus_familiar_plan": difference("familiar", "correct_plan_committed", "correct_plan_committed"),
            "held_minus_base_plan": difference("base", "correct_plan_committed", "correct_plan_committed"),
        },
        "archives": hashes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archives", type=Path)
    parser.add_argument("even")
    parser.add_argument("odd")
    parser.add_argument("--plain", action="store_true")
    sys.stdout.write(json.dumps(assess(**vars(parser.parse_args())), indent=2) + "\n")
