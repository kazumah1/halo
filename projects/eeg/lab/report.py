"""Offline, matched scoring of complete one-response archives under the frozen direct protocol."""

import argparse
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from projects.eeg.lab import plan_control, run, task
from projects.eeg.transfer_study.receipts import CANDIDATE

MANIFEST = Path(__file__).resolve().parents[3] / "agent-docs/eeg/transfer-study/direct-panels.json"
ALIASES = {
    "base": "eeg-base",
    "large": "eeg-large",
    "spectral": "eeg-sft-" + CANDIDATE,
    "direct": "eeg-sft-580625dbf3d733420f43c5718794b3a65a78275de8a6656f6f5d5feae690d3f0",
}
CONTRASTS = (("direct", "base"), ("spectral", "base"), ("large", "direct"), ("direct", "ablation"))
DRAWS = 10000


def _models(header, panels, used):
    models = header.get("models")
    order = header.get("panels")
    if (
        not isinstance(models, dict)
        or not models
        or not isinstance(order, list)
        or sorted(order) != sorted(panels)
        or set(header) != {"models", "panels", "sampling", "seeds", "n"}
        or task.encode(header["sampling"]) != task.encode(run.SAMPLING)
        or task.encode(header["seeds"]) != task.encode(run.SEEDS)
        or type(header["n"]) is not int
    ):
        raise ValueError("Unexpected coverage, settings or seeds")
    for arm, alias in models.items():
        if arm in ALIASES:
            valid = alias == ALIASES[arm]
        else:
            valid = (
                arm == "ablation"
                and isinstance(alias, str)
                and re.fullmatch(r"eeg-sft-[0-9a-f]{64}", alias)
                and alias not in ALIASES.values()
            )
        if not valid or arm in used or alias in used.values():
            raise ValueError(f"Invalid or repeated model: {arm}")
        used[arm] = alias
    return models


def _load(root, panels, files):
    models, archives, records = {}, [], defaultdict(dict)
    for path in files:
        data = path.read_bytes()
        lines = data.splitlines()
        if not lines:
            raise ValueError("Empty archive")
        header = json.loads(lines[0], object_pairs_hook=task.unique_object)
        arms = _models(header, panels, models)
        if header["n"] != len(lines) - 1:
            raise ValueError("Archive length mismatch")
        jobs = run.tasks(root, header["panels"], arms)
        for (key, _), line in zip(jobs, lines[1:], strict=True):
            row = json.loads(line, object_pairs_hook=task.unique_object)
            if (
                set(row) != set(key) | {"text", "finish", "usage", "transport_retries"}
                or any(task.encode(row[k]) != task.encode(v) for k, v in key.items())
                or not isinstance(row["text"], (str, type(None)))
                or not isinstance(row["finish"], str)
                or type(row["transport_retries"]) is not int
                or row["transport_retries"] not in range(4)
            ):
                raise ValueError(f"Archive mismatch at {key}")
            records[key["panel"], key["variant"]][key["arm"], key["id"], key["seed"]] = row
        archives.append({"sha256": sha256(data).hexdigest(), "header": header})
    if not models:
        raise ValueError("No archives")
    return models, archives, records


def _stratum(a, b):
    if "rows" in a:
        if a["family"] != b["family"]:
            raise ValueError("Mismatched pair family")
        return a["family"]
    changed = {k for k, v in a["answer"].items() if b["answer"][k] != v}
    if changed == {"contrast"}:
        return "reversal"
    if changed == {"minimum_count"}:
        return "minimum"
    if changed:
        raise ValueError("Unexpected plan pair")
    return "equivalent"


def _grade(case, text):
    if "rows" not in case:
        metrics = plan_control.grade(case, text)
        return metrics | {"plan": metrics["solve"]}
    result = task.grade(case, text)
    try:
        obj = json.loads(text, object_pairs_hook=task.unique_object)
        result["parse"] = isinstance(obj, dict)
    except (ValueError, RecursionError, TypeError):
        obj = None
        result["parse"] = False
    failing = bool(task.solve(case["rows"], case)["failed"])
    result["failing"] = failing
    result["eligible"] = not failing
    result["qc_failing"] = failing and result["qc"]
    result["difference_eligible"] = result.pop("difference") and not failing
    result["solve_eligible"] = not failing and result["solve"]
    result["solve_failing"] = failing and result["solve"]
    result["invalid_eligible"] = not failing and not result["schema"]
    result["invalid_failing"] = failing and not result["schema"]
    result["missed_failures"] = failing and result["schema"] and obj["difference"] is not None
    result["refusals_eligible"] = not failing and result["schema"] and obj["decision"] == "insufficient"
    result["inconsistent"] = result["schema"] and ((obj["difference"] is None) != (obj["decision"] == "insufficient"))
    return result


def _summary(arm, pairs, records):
    totals, finish = Counter(), Counter()
    strata, seeds, per_pair = defaultdict(Counter), defaultdict(Counter), {}
    for pair, (a, b) in sorted(pairs.items()):
        counts = Counter()
        group = _stratum(a, b)
        for seed in run.SEEDS:
            trial = Counter(requests=2, pairs=1)
            metrics = []
            for case in (a, b):
                row = records[arm, case["id"], seed]
                finish[row["finish"]] += 1
                trial["transport_retries"] += row["transport_retries"]
                score = _grade(case, row["text"])
                metrics.append(score)
                trial.update(score)
                trial["parse_errors"] += not score["parse"]
                trial["schema_errors"] += not score["schema"]
            trial["complete"] = all(m["solve"] for m in metrics)
            trial["both_plans"] = all(m["plan"] for m in metrics)
            counts.update(trial)
            seeds[seed].update(trial)
        totals.update(counts)
        strata[group].update(counts)
        per_pair[pair] = counts
    return dict(totals, finish=finish, strata=dict(strata), by_seed=dict(seeds)), per_pair


def _comparisons(pairs, scores):
    """Average seeds within table. Resample the same tables for all arms and metrics."""
    groups = defaultdict(list)
    for i, key in enumerate(sorted(pairs)):
        groups[_stratum(*pairs[key])].append(i)
    rng = np.random.default_rng(0)
    sample = np.column_stack([rng.choice(group, (DRAWS, len(group))) for _, group in sorted(groups.items())])
    contrasts = {}
    for a, b in CONTRASTS:
        if a not in scores or b not in scores:
            continue
        effects = {}
        for metric in ("complete", "both_plans", "solve", "plan"):
            denom = "pairs" if metric in ("complete", "both_plans") else "requests"
            delta = np.array(
                [(scores[a][k][metric] - scores[b][k][metric]) / scores[a][k][denom] for k in sorted(pairs)]
            )
            effects[metric] = {
                "delta": float(delta.mean()),
                "ci95": np.quantile(delta[sample].mean(axis=1), [0.025, 0.975]).tolist(),
                "gained": int((delta > 0).sum()),
                "lost": int((delta < 0).sum()),
            }
        contrasts[a + "_minus_" + b] = effects
    return contrasts


def score(root, files):
    frozen = MANIFEST.read_bytes()
    if (root / "panels.json").read_bytes() != frozen:
        raise ValueError("Wrong frozen manifest")
    models, archives, records = _load(root, json.loads(frozen), files)
    panels = {}
    for (panel, variant), responses in records.items():
        pairs = defaultdict(list)
        for line in (root / f"{panel}.jsonl").read_bytes().splitlines():
            case = json.loads(line)
            pairs[case["pair"]].append(case)
        arms, scores = {}, {}
        for arm in models:
            arms[arm], scores[arm] = _summary(arm, pairs, responses)
        panels.setdefault(panel, {})[variant] = {
            "units": len(pairs),
            "arms": arms,
            "comparisons": _comparisons(pairs, scores),
        }
    return {
        "manifest_sha256": sha256(frozen).hexdigest(),
        "models": models,
        "archives": archives,
        "bootstrap": {"draws": DRAWS, "seed": 0, "unit": "pair", "strata": "family or plan change"},
        "panels": panels,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    report = score(args.root, args.files)
    with args.output.open("x") as stream:
        json.dump(report, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
