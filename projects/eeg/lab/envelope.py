"""Post hoc answer-format sensitivity on panels common to local and hosted models."""

import argparse
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from projects.eeg.lab import frontier, panels, report, run, task

COMMON = {"unseen": "table", "synthetic": "plan", "blind": "plan"}
FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.DOTALL)
MODES = ("strict", "fence", "terminal")


def unwrap(text, mode):
    """Accept one complete object. Never choose between candidate answers or change its contents."""
    if mode == "strict" or not isinstance(text, str):
        return text
    body = text.strip()
    if "```" in body:
        start = body.index("```")
        match = FENCE.fullmatch(body[start:])
        if not match or "```" in match[1]:
            return text
        prefix, obj = body[:start], match[1]
    elif mode == "terminal" and "{" in body:
        start = body.index("{")
        prefix, obj = body[:start], body[start:]
    else:
        return text
    if prefix and (
        mode != "terminal"
        or set(prefix).intersection("{}")
        or prefix.count("[") != prefix.count("]")
        or not any(c.isalpha() for c in prefix)
    ):
        return text
    try:
        if isinstance(json.loads(obj, object_pairs_hook=task.unique_object), dict):
            return obj
    except (ValueError, RecursionError):
        pass
    return text


def _metrics(case, row, mode):
    raw = row["text"]
    text = unwrap(raw, mode)
    score = report._grade(case, text)
    counts = Counter(score)
    counts.update(
        requests=1,
        changed=text != raw,
        truncated=row["finish"] == "length",
        unknown_finish=not row["finish"],
        parse_errors=not score["parse"],
        schema_errors=not score["schema"],
        wrong_plan=score["schema"] and not score["plan"],
    )
    if "rows" in case:
        # Keep frontier.score's unconditional difference count as well as report._grade's conditional count.
        counts["difference"] = int(
            score["difference_eligible"] or (score["failing"] and score["schema"] and not score["missed_failures"])
        )
        fields = dict.fromkeys(task.PLAN, False)
        if score["schema"]:
            obj = json.loads(text, parse_float=Decimal, object_pairs_hook=task.unique_object)
            for key in fields:
                if key == "sites":
                    fields[key] = sorted(obj[key]) != sorted(case[key])
                elif key == "margin":
                    fields[key] = obj[key] != task.number(case[key])
                else:
                    fields[key] = obj[key] != case[key]
    else:
        fields = {
            k: score["schema"] and not score[k]
            for k in ("roi", "direction", "minimum", "flags", "mapping", "protocol")
        }
    counts.update({"wrong_" + key: value for key, value in fields.items()})
    return counts


def _summarize(items, responses, mode):
    totals, per_pass = Counter(), {}
    for label, rows in responses.items():
        counts, pairs = Counter(), defaultdict(list)
        for case, row in zip(items, rows, strict=True):
            stats = _metrics(case, row, mode)
            pairs[case["pair"]].append(stats)
            counts.update(stats)
        for pair in pairs.values():
            if len(pair) != 2:
                raise ValueError("Broken pair")
            counts.update(pairs=1, complete=all(m["solve"] for m in pair), both_plans=all(m["plan"] for m in pair))
        per_pass[label] = counts
        totals.update(counts)
    return dict(totals, by_pass=per_pass)


def _hosted(files, items, responses):
    expected = [
        (name, case, prompt)
        for name, variant in COMMON.items()
        for kind, case, prompt in panels.requests_for(name, items[name])
        if kind == variant
    ]
    passes, archives = Counter(), []
    if len({p.resolve() for p in files}) != len(files):
        raise ValueError("Repeated hosted archive")
    for path in files:
        data = path.read_bytes()
        rows = [json.loads(line, object_pairs_hook=task.unique_object) for line in data.splitlines()]
        if not rows or rows[0]["model"] not in frontier.MODELS:
            raise ValueError("Unrecognized hosted archive")
        model = rows[0]["model"]
        passes[model] += 1
        label = f"pass-{passes[model]}"
        for (name, case, prompt), row in zip(expected, rows, strict=True):
            if (
                row["model"] != model
                or row["panel"] != name
                or row["id"] != case["id"]
                or row["request"] != task.fingerprint(frontier.payload(model, prompt))
                or not isinstance(row["text"], (str, type(None)))
                or not isinstance(row["finish"], (str, type(None)))
            ):
                raise ValueError("Mismatched hosted request")
            responses[name][model].setdefault(label, []).append(row)
        archives.append({"sha256": sha256(data).hexdigest(), "model": model, "pass": label})
    if passes.keys() != frontier.MODELS.keys() or max(passes.values()) > 3:
        raise ValueError("Expected one to three passes per hosted model")
    return archives


def score(root, local, hosted):
    frozen = report.MANIFEST.read_bytes()
    if (root / "panels.json").read_bytes() != frozen:
        raise ValueError("Wrong frozen manifest")
    models, archives, records = report._load(root, json.loads(frozen), local)
    if models.keys() != {"direct", "base", "spectral", "ablation", "large"}:
        raise ValueError("Expected all five local arms")
    items = {name: list(map(json.loads, (root / f"{name}.jsonl").read_bytes().splitlines())) for name in COMMON}
    responses = {name: defaultdict(dict) for name in COMMON}
    for name, variant in COMMON.items():
        rows = records[name, variant]
        for arm in models:
            for seed in run.SEEDS:
                responses[name][arm][f"seed-{seed}"] = [rows[arm, case["id"], seed] for case in items[name]]
    providers = _hosted(hosted, items, responses)
    results = {}
    for name, cases in items.items():
        results[name] = {}
        for mode in MODES:
            arms = {arm: _summarize(cases, rows, mode) for arm, rows in responses[name].items()}
            delta = {
                k: (arms["direct"][k] - arms["base"][k]) / arms["base"][denom]
                for k, denom in (
                    ("complete", "pairs"),
                    ("both_plans", "pairs"),
                    ("solve", "requests"),
                    ("plan", "requests"),
                )
            }
            results[name][mode] = {"arms": arms, "direct_minus_base": delta}
    return {"manifest_sha256": sha256(frozen).hexdigest(), "local": archives, "hosted": providers, "panels": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--local", required=True, nargs="+", type=Path)
    parser.add_argument("--hosted", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = score(args.root, args.local, args.hosted)
    with args.output.open("x") as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
