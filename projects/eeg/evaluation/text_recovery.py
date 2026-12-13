"""Estimate two post hoc JSON client policies on archived first responses, without new generation."""

import argparse
import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import VerifierSpec
from projects.eeg.contracts.spectral_tools import TOOL_LIMIT, TURN_LIMIT
from projects.eeg.data.demonstrations import _align_ids, _dispatch
from projects.eeg.environment.episode import SpectralEpisode
from projects.eeg.evaluation.matched_comparison import BOOTSTRAP_DRAWS, paired_difference
from projects.eeg.halo.bundle import verify_pilot_bundle

POLICIES = ("verbatim", "context")


def _unique(pairs: list) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Repeated JSON key")
    return obj


def first_response(messages: list[dict]) -> tuple[list, dict | None]:
    """Return only the executed tool prefix and the first text turn, before any reminder."""
    calls = []
    turns = 0
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        turns += 1
        actions = message.get("tool_calls") or []
        if not actions:
            if len(calls) >= TOOL_LIMIT or turns > TURN_LIMIT:
                return calls, None
            try:
                obj = json.loads(message["content"], object_pairs_hook=_unique)
            except (TypeError, ValueError):
                return calls, None
            return calls, obj if isinstance(obj, dict) else None
        for j, action in enumerate(actions, i + 1):
            reply = messages[j]
            if reply["role"] != "tool" or reply["tool_call_id"] != action["id"]:
                raise ValueError("Tool reply out of order")
            calls.append((action["function"], reply["content"]))
    return calls, None


def _remap(args: dict, ids: dict) -> dict:
    return {
        key: ids.get(value, value) if key in {"plan_id", "receipt_id", "qc_id"} else value
        for key, value in args.items()
    }


def replay_prefix(public: Path, task_id: str, calls: list) -> tuple[SpectralEpisode, dict]:
    episode = SpectralEpisode(public, load_public_case(public, task_id), contract_version="v4")
    ids = {}
    for function, reply in calls:
        if reply.startswith("Error"):
            continue
        args = _remap(json.loads(function["arguments"]), ids)
        recorded = json.loads(reply)
        result = json.loads(_dispatch(episode, function["name"], args))
        _align_ids(recorded, result, ids)
        if _remap(recorded, ids) != result or episode.submission is not None:
            raise ValueError("Tool replay disagrees with the archived prefix")
    return episode, ids


def submit_text(episode: SpectralEpisode, obj: dict, ids: dict, *, context: bool) -> bool:
    """Attempt a submission without consulting the reference answer or correcting supplied fields."""
    if context:
        defaults = {"task_id": episode.case.task_id, "plan_id": episode.plan_id}
        if obj.get("status") == "abstain":
            defaults.update(
                condition_labels=[],
                condition_values=None,
                condition_unit=None,
                contrast_value=None,
                contrast_unit=None,
                direction=None,
            )
        elif "condition_values" in obj:
            defaults.update(status="ok", abstention_reason=None)
        obj = defaults | obj
    try:
        episode.submit_result(_remap(obj, ids))
    except (TypeError, ValueError):
        return False
    return True


def score(public: Path, item: dict, row: dict) -> dict:
    calls, obj = first_response(row["messages"])
    success = row["success"]
    reminded = bool(row["info"].get("eeg_submission_nudged"))
    direct = success and not reminded
    result = {"native": success, "native_direct": direct, "reminders": reminded, "json": obj is not None}
    for policy in POLICIES:
        recorded = correct = False
        if obj is not None:
            episode, ids = replay_prefix(public, row["id"], calls)
            recorded = submit_text(episode, obj, ids, context=policy == "context")
            if recorded:
                correct = episode.grade(VerifierSpec.model_validate_json(item["verifier_spec"])).success
        # A recorded wrong answer terminates the episode even if the original reminder would have helped.
        result[policy + "_recorded"] = recorded
        result[policy + "_correct"] = correct
        result[policy + "_direct"] = correct if recorded else direct
        result[policy + "_fallback"] = correct if recorded else success
        result[policy + "_lost"] = recorded and not correct and success
        result[policy + "_gained"] = correct and not success
    return result


def audit(cohort: Path, archives: Path, report: Path) -> dict:
    # Only the archive verifier needs the full Halo serving dependencies.
    from projects.eeg.halo.pilot_comparison import read_matched_pair  # noqa: PLC0415
    from projects.eeg.halo.serving_provenance import SAMPLING_SEED_KEY  # noqa: PLC0415

    raw = report.read_bytes()
    original = json.loads(raw)
    freeze_path = cohort / "trusted/freeze.json"
    freeze = json.loads(freeze_path.read_bytes())
    identity = verify_pilot_bundle(cohort, freeze_path, split="blind_test")
    if identity != original["cohort"] or freeze["contract_version"] != "v4" or len(original["repetitions"]) != 3:
        raise ValueError("Wrong cohort, contract or repetition count")
    dataset = (cohort / "trusted/blind_test.jsonl").read_bytes()
    items = {item["task_id"]: item for item in map(json.loads, dataset.splitlines())}
    clusters = {f["task_id"]: f["signal_sha256"] for f in freeze["inputs"]}
    pooled = {arm: {key: Counter() for key in items} for arm in ("base", "trained")}
    per_seed = []
    for rep in original["repetitions"]:
        folder = archives / f"rep-{rep['training_seed']}"
        settings, _, digests = read_matched_pair(folder, freeze, dataset, rep["checkpoint"])
        if digests != rep["archive_sha256"] or settings[SAMPLING_SEED_KEY] != rep["sampling_seed"]:
            raise ValueError("Archive digest or seed mismatch")
        counts = {"training_seed": rep["training_seed"], "sampling_seed": rep["sampling_seed"]}
        for arm in pooled:
            records = (folder / f"{arm}-trajectories.jsonl").read_bytes().splitlines()[1:]
            summary = Counter()
            for row in map(json.loads, records):
                metrics = score(cohort / "public", items[row["id"]], row)
                summary.update(metrics)
                pooled[arm][row["id"]].update(metrics)
            native = rep["all"][arm]
            if (
                summary["native"] != native["success"]["count"]
                or summary["native_direct"] != native["success_without_nudge"]["count"]
            ):
                raise ValueError("Original outcome totals disagree")
            counts[arm] = dict(summary)
        per_seed.append(counts)
    totals = {arm: {key: sum(r[arm][key] for r in per_seed) for key in per_seed[0][arm]} for arm in pooled}
    comparisons = {}
    for policy in POLICIES:
        for suffix in ("direct", "fallback"):
            key = policy + "_" + suffix
            diffs = {i: (pooled["trained"][i][key] - pooled["base"][i][key]) / len(per_seed) for i in items}
            comparisons[key] = paired_difference(diffs, clusters, seed=0, draws=BOOTSTRAP_DRAWS)
    return {
        "source_report_sha256": sha256(raw).hexdigest(),
        "episodes_per_arm": len(items) * len(per_seed),
        "post_hoc": True,
        "per_seed": per_seed,
        "totals": totals,
        "trained_minus_base": comparisons,
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": 0, "confidence": 0.95},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "archives", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(audit(args.cohort, args.archives, args.report), indent=2, sort_keys=True) + "\n")
