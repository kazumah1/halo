"""Independent statistics for the predeclared base-versus-trained comparison (evaluation-design.md, sections 4 and 7).

Both models run on the same frozen cases. Each case's expected outcome (answerable, or the abstention it requires)
comes from this branch's reference on the public bundle. Every run file is one sample or seed; samples are pooled per
case. The primary metric is overall binary success, compared per case with a bootstrap interval over cases, and
repeated with cases clustered by recording, since paired requests share a recording.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from projects.eeg.contracts.loading import load_public_case, load_signal
from projects.eeg.contracts.records import VerifierSpec
from projects.eeg.evaluation.trajectory_audit import stated_minimum
from projects.eeg.reference.adapter import reference_result

BOOTSTRAP_DRAWS = 10_000
CONFIDENCE = 0.95


def _episodes(path: Path) -> list[dict]:
    text = gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()
    return [row for row in map(json.loads, text.splitlines()) if row.get("type") == "episode"]


def _submitted_status(messages: list[dict]) -> str | None:
    """Status of the recorded submission: the submit_result call answered without an error."""
    replies = {m.get("tool_call_id"): m["content"] for m in messages if m["role"] == "tool"}
    for message in messages:
        for call in message.get("tool_calls") or []:
            reply = replies.get(call["id"]) or "Error"
            if call["function"]["name"] == "submit_result" and not reply.startswith("Error"):
                arguments = json.loads(call["function"]["arguments"])
                return arguments["submission"]["status"]
    return None


def episode_outcome(row: dict) -> dict:
    """The section 4 events of one episode."""
    tool_replies = [m["content"] for m in row["messages"] if m["role"] == "tool"]
    stats = row.get("stats") or {}
    return {
        "success": bool(row["success"]),
        "submitted": _submitted_status(row["messages"]),
        "tool_calls": len(tool_replies),
        "invalid_tool_calls": sum(reply.startswith("Error") for reply in tool_replies),
        "truncated": bool(
            row.get("truncated") or stats.get("length_capped") or row["info"].get("output_budget_exhausted")
        ),
        "nudged": bool(row["info"].get("eeg_submission_nudged")),
    }


def expected_outcomes(public_root: Path, dataset: Path) -> dict[str, dict]:
    """Per case: family, minimum wording, recording digest and the reference outcome under the required plan."""
    cases = {}
    for row in map(json.loads, dataset.read_text().splitlines()):
        verifier = VerifierSpec.model_validate_json(row["verifier_spec"])
        case = load_public_case(public_root, row["task_id"])
        result = reference_result(case, load_signal(public_root, case), verifier.required_plan)
        cases[case.task_id] = {
            "family": case.family,
            "wording": stated_minimum(case.goal)[0],
            "recording": case.input_digest,
            "expected": result.get("reason") or "answerable",
        }
    return cases


def _pooled(paths: list[Path], cases: dict) -> dict[str, list[dict]]:
    pooled = defaultdict(list)
    for path in paths:
        for row in _episodes(path):
            pooled[row["id"]].append(episode_outcome(row))
    if pooled.keys() != cases.keys():
        raise ValueError(f"run covers {len(pooled)} tasks, cohort has {len(cases)}")
    counts = {len(samples) for samples in pooled.values()}
    if len(counts) != 1:
        raise ValueError(f"unequal samples per task: {sorted(counts)}")
    return pooled


def _rate(numerator: int, denominator: int) -> dict:
    return {"count": numerator, "of": denominator, "rate": None if denominator == 0 else numerator / denominator}


def section4_metrics(pooled: dict[str, list[dict]], cases: dict, task_ids: list[str]) -> dict:
    """Answerable accuracy, legitimate-abstention accuracy, false-abstention rate, invalid-tool rate, truncations,
    and, when every sample records it, how many episodes needed the submission nudge and how many succeeded without
    it."""
    samples = [(cases[t], s) for t in task_ids for s in pooled[t]]
    answerable = [s for c, s in samples if c["expected"] == "answerable"]
    abstain = [s for c, s in samples if c["expected"] != "answerable"]
    metrics = {
        "episodes": len(samples),
        "success": _rate(sum(s["success"] for _, s in samples), len(samples)),
        "answerable_accuracy": _rate(sum(s["success"] for s in answerable), len(answerable)),
        "legitimate_abstention_accuracy": _rate(sum(s["success"] for s in abstain), len(abstain)),
        "false_abstention_rate": _rate(sum(s["submitted"] == "abstain" for s in answerable), len(answerable)),
        "invalid_tool_rate": _rate(
            sum(s["invalid_tool_calls"] for _, s in samples), sum(s["tool_calls"] for _, s in samples)
        ),
        "truncations": sum(s["truncated"] for _, s in samples),
    }
    if all("nudged" in s for _, s in samples):
        metrics["nudged"] = sum(s["nudged"] for _, s in samples)
        metrics["success_without_nudge"] = _rate(
            sum(s["success"] and not s["nudged"] for _, s in samples), len(samples)
        )
    return metrics


def _interval(draws: np.ndarray) -> list[float]:
    tail = (1 - CONFIDENCE) / 2
    return [float(np.quantile(draws, tail)), float(np.quantile(draws, 1 - tail))]


def paired_difference(diffs: dict[str, float], clusters: dict[str, str], seed: int, draws: int) -> dict:
    """Mean per-case success difference with percentile bootstraps over cases and over recordings."""
    task_ids = sorted(diffs)
    values = np.array([diffs[t] for t in task_ids])
    rng = np.random.default_rng(seed)
    by_case = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    groups = defaultdict(list)
    for t in task_ids:
        groups[clusters[t]].append(diffs[t])
    sums = np.array([sum(g) for g in groups.values()])
    sizes = np.array([len(g) for g in groups.values()])
    picks = rng.integers(0, len(sums), size=(draws, len(sums)))
    by_recording = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    return {
        "cases": len(values),
        "recordings": len(sums),
        "mean_difference": float(values.mean()),
        "case_bootstrap_interval": _interval(by_case),
        "recording_bootstrap_interval": _interval(by_recording),
    }


def exact_sign_test(gains: int, losses: int) -> float:
    """Two-sided exact binomial p-value on the discordant cases (McNemar's exact test with one sample per case)."""
    n = gains + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(gains, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def _paired(base: dict, trained: dict, cases: dict, solved, seed: int, draws: int) -> dict:
    task_ids = sorted(cases)
    means = {
        name: {t: float(np.mean([solved(s) for s in pooled[t]])) for t in task_ids}
        for name, pooled in (("base", base), ("trained", trained))
    }
    diffs = {t: means["trained"][t] - means["base"][t] for t in task_ids}
    gains = sum(d > 0 for d in diffs.values())
    losses = sum(d < 0 for d in diffs.values())
    return {
        **paired_difference(diffs, {t: cases[t]["recording"] for t in task_ids}, seed, draws),
        "cases_gained": gains,
        "cases_lost": losses,
        "exact_sign_test_p": exact_sign_test(gains, losses),
        "bootstrap": {"draws": draws, "seed": seed, "confidence": CONFIDENCE},
    }


def compare(base: dict, trained: dict, cases: dict, seed: int = 0, draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Matched report: section 4 metrics per model overall and by family and wording, the paired primary metric, and
    the same paired metric counting only successes that needed no submission nudge, when every sample records it."""
    task_ids = sorted(cases)
    records_nudge = all("nudged" in s for pooled in (base, trained) for t in task_ids for s in pooled[t])
    groups = {"all": task_ids}
    for key in ("family", "wording", "expected"):
        for value in sorted({cases[t][key] for t in task_ids}):
            groups[f"{key}={value}"] = [t for t in task_ids if cases[t][key] == value]
    return {
        "samples_per_case": {"base": len(base[task_ids[0]]), "trained": len(trained[task_ids[0]])},
        "primary": _paired(base, trained, cases, lambda s: s["success"], seed, draws),
        **(
            {"without_nudge": _paired(base, trained, cases, lambda s: s["success"] and not s["nudged"], seed, draws)}
            if records_nudge
            else {}
        ),
        "groups": {
            name: {
                "cases": len(ids),
                **{m: section4_metrics(p, cases, ids) for m, p in (("base", base), ("trained", trained))},
            }
            for name, ids in groups.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", required=True, type=Path, nargs="+", help="Base-model trajectories, one file per sample"
    )
    parser.add_argument(
        "--trained", required=True, type=Path, nargs="+", help="Trained-model trajectories, one per seed"
    )
    parser.add_argument("--public-root", required=True, type=Path, help="Public cases of the cohort")
    parser.add_argument("--dataset", required=True, type=Path, help="Frozen development.jsonl of the cohort")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cohort = expected_outcomes(args.public_root, args.dataset)
    report = compare(_pooled(args.base, cohort), _pooled(args.trained, cohort), cohort, args.seed)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
