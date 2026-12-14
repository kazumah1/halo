"""Regrade one exploratory hosted checklist pass alongside the three archived Qwen arms at seed 1042."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from projects.eeg.contracts.records import VerifierSpec
from projects.eeg.contracts.spectral_tools import SUBMISSION_TEXT_NUDGE, USER_TEMPLATE
from projects.eeg.evaluation import text_recovery
from projects.eeg.evaluation.checklist import checklist_provenance
from projects.eeg.evaluation.pair_transfer import decision_record
from projects.eeg.evaluation.trajectory_audit import episode_record, primary_cause
from projects.eeg.halo.native_artifacts import verify_native_artifacts
from projects.eeg.halo.release_eval import EVIDENCE
from projects.eeg.transfer_study import replay, report

MODEL = "openai/gpt-5.4"
SEED = 1042
PAIR = ("native", "native_direct", "verbatim_direct", "correct_plan_committed", "correct_decision_reached")


def _hosted(folder, expected, identity, freeze, encoded, seed=SEED):
    payload = (folder / "checklist-trajectories.jsonl").read_bytes()
    raw = (folder / "checklist-results.json").read_bytes()
    verified = verify_native_artifacts(freeze, encoded, json.loads(raw), payload, checklist_control=True)
    meta, *rows = map(json.loads, payload.splitlines())
    rollout = expected["rollout"] | {"model_name": MODEL, "request_timeout": 195}
    if meta != (expected | {"model": MODEL, "rollout": rollout}) or verified["native_trajectories"] != len(rows):
        raise ValueError("Unexpected hosted metadata or incomplete native trajectories")
    hashes = {"results_sha256": report.digest(raw), "trajectories_sha256": report.digest(payload)}
    receipt = folder / "run.json"
    if receipt.exists():
        saved = report.read(receipt)
        if (
            saved["model"] != MODEL
            or saved["cohort"] != identity
            or saved["checklist"] != checklist_provenance()
            or saved["requested_seed"] != seed
            or saved["request_timeout"] != 195
            or saved["archive_sha256"]
            != {
                "checklist-results.json": hashes["results_sha256"],
                "checklist-trajectories.jsonl": hashes["trajectories_sha256"],
            }
        ):
            raise ValueError("Hosted receipt mismatch")
    return rows, hashes


def _native(public, row, verifier):
    """Replay accepted tools up to the recorded submission, including calls made after a text reminder."""
    messages = row["messages"]
    calls, _ = text_recovery.first_response([m for m in messages if m["role"] != "assistant" or m.get("tool_calls")])
    submitted = None
    prefix = []
    for function, reply in calls:
        if reply.startswith("Error"):
            continue
        if submitted is not None:
            raise ValueError("Tool executed after submission")
        if function["name"] == "submit_result":
            if json.loads(reply) != {"recorded": True}:
                raise ValueError("Unexpected submission receipt")
            submitted = json.loads(function["arguments"])["submission"]
        else:
            prefix.append((function, reply))
    episode, ids = text_recovery.replay_prefix(public, row["id"], prefix)
    initial = USER_TEMPLATE.format(goal=episode.case.goal, recording_handle=episode.case.recording_handle)
    users = [m["content"] for m in messages if m["role"] == "user"]
    if users != ([initial, SUBMISSION_TEXT_NUDGE] if row["info"].get("eeg_submission_nudged") else [initial]):
        raise ValueError("Different question or reminder")
    if submitted is not None and not text_recovery.submit_text(episode, submitted, ids, context=False):
        raise ValueError("Recorded submission rejected on replay")
    grade = episode.grade(verifier)
    if (
        row["success"] is not grade.success
        or row["info"]["eeg_solved"] is not grade.success
        or row["info"]["eeg_grade_reason"] != grade.reason
        or row["reward"] != grade.reward
    ):
        raise ValueError("Recomputed native verdict disagrees")
    return grade.success


def _summarize(public, items, tasks, pairs, rows):
    totals, errors, fields = Counter(), Counter(), Counter()
    metrics = {}
    for row in rows:
        key = row["id"]
        outcome = decision_record(row, tasks[key])
        if outcome["infrastructure_loss"]:
            raise ValueError("Incomplete generation")
        verifier = VerifierSpec.model_validate_json(items[key]["verifier_spec"])
        passed = _native(public, row, verifier)
        client = text_recovery.score(public, items[key], row)
        record = episode_record(row, verifier, "v4")
        metrics[key] = outcome | client
        totals.update(
            {
                k: int(metrics[key][k])
                for k in (
                    *PAIR,
                    "reminders",
                    "submission_recorded",
                    "truncated",
                    "false_abstention",
                    "wrong_direction_submitted",
                    "json",
                    "verbatim_recorded",
                )
            }
        )
        totals.update(
            requests=1,
            no_accepted_plan=record["accepted_plan_correct"] is None,
            incorrect_plan=record["accepted_plan_correct"] is False,
            incorrect_minimum=bool(record["accepted_minimum_error"]),
            tool_attempts=row["info"]["eeg_tool_attempts"],
        )
        fields.update(record["plan_field_errors"])
        if not passed:
            errors[primary_cause(record)] += 1
    if totals["no_accepted_plan"] + totals["incorrect_plan"] + totals["correct_plan_committed"] != len(items):
        raise ValueError("Inconsistent plan accounting")
    relation = defaultdict(Counter)
    trials = {}
    for pair in pairs:
        a, b = (metrics[t] for t in pair["tasks"])
        trial = {k: int(a[k] and b[k]) for k in PAIR}
        relation[pair["pair_type"]].update(trial, pairs=1)
        trials[pair["lineage"]] = trial
    return {
        "episodes": totals,
        "failure_causes": errors,
        "attempted_plan_errors": fields,
        "pairs": {"pairs": len(trials), **{k: sum(t[k] for t in trials.values()) for k in PAIR}},
        "by_relation": dict(relation),
    }, trials


def compare(kit, archive, panel="synthetic", seed=SEED):
    if panel not in ("synthetic", "blind") or seed not in (1042, 1043, 1044):
        raise ValueError("Unknown native panel or seed")
    root = kit / "cohorts" / panel
    replay.verify_panel(root, replay.panel_spec(root))
    public, identity, freeze, encoded, items, tasks, pairs = report.prepare(root)
    original = report.read(EVIDENCE.parents[1] / f"transfer-study/results/{panel}.json")
    if identity != original["identity"]:
        raise ValueError("Wrong synthetic cohort")
    results, trials = {}, {}
    settings = None
    for name in ("base", "original", "candidate", MODEL):
        if name == MODEL:
            rows, hashes = _hosted(archive, settings, identity, freeze, encoded, seed)
        else:
            folder = kit / "archives" / panel / str(seed) / name
            arm = "checklist" if name == "base" else "trained_checklist"
            receipt = report.CANDIDATE if name == "candidate" else report.ORIGINAL
            meta, rows, hashes = report.validate_arm(folder, arm, seed, receipt, identity, freeze, encoded)
            saved = original["results"][name + "_checklist"]
            if hashes != saved["archives"][seed - 1042] or (settings is not None and settings != meta):
                raise ValueError("Qwen release archive or settings changed")
            settings = meta
        summary, matched = _summarize(public, items, tasks, pairs, rows)
        if name != MODEL:
            reference = {r["recording"]: {k: int(r[k]) for k in PAIR} for r in saved["trials"] if r["seed"] == seed}
            if matched != reference:
                raise ValueError("Qwen regrade differs from the release")
        results[name] = summary | {"archive_sha256": hashes}
        trials[name] = matched
    contrasts = {}
    for name, local in trials.items():
        if name != MODEL:
            comparisons = {}
            for metric in PAIR:
                delta = Counter(trials[MODEL][p][metric] - local[p][metric] for p in local)
                comparisons[metric] = {"hosted_only": delta[1], "qwen_only": delta[-1], "tied": delta[0]}
            contrasts[name] = comparisons
    return {
        "cohort": identity,
        "qwen_seed": seed,
        "hosted_sampling_attested": False,
        "hosted_checkpoint_attested": False,
        "results": results,
        "matched_pairs": contrasts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("kit", "archive", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--panel", choices=("synthetic", "blind"), default="synthetic")
    parser.add_argument("--seed", type=int, choices=(1042, 1043, 1044), default=1042)
    args = parser.parse_args()
    scores = compare(args.kit, args.archive, args.panel, args.seed)
    with args.output.open("x") as stream:
        json.dump(scores, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
