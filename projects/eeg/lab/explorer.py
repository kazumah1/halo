"""Export the archived plain-table responses to the synthetic holdout as a static script."""

import argparse
import json
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from projects.eeg.lab import panels, report, run, task

ARMS = ("base", "spectral", "direct", "large", "ablation")


def _answer(case, response):
    text = response["text"]
    grade = task.grade(case, text)
    result = {"text": text, "finish": response["finish"], "grade": grade}
    if grade["schema"]:
        obj = json.loads(text, parse_float=Decimal)
        wrong = []
        for key in task.PLAN:
            expected = case[key]
            if key == "sites":
                matches = sorted(obj[key]) == sorted(expected)
            elif key == "margin":
                matches = obj[key] == task.number(expected)
            else:
                matches = obj[key] == expected
            if not matches:
                wrong.append(key)
        if bool(wrong) == grade["plan"]:
            raise ValueError("Displayed plan differs from the frozen grade")
        result.update(
            wrong=wrong,
            failed=obj["failed"],
            difference=None if obj["difference"] is None else str(obj["difference"]),
            decision=obj["decision"],
        )
    return result


def _request(case, records, arms):
    target = task.solve(case["rows"], case)
    indices = {
        (row["condition"], row["site"]): i
        for i, row in enumerate(case["rows"], 1)
        if row["feature"] == target["feature"]
    }
    selected = [[indices[target[k], site] for k in ("first", "second")] for site in target["sites"]]
    contrasts = []
    if not target["failed"]:
        for i, j in selected:
            values = [task.number(case["rows"][k - 1]["value"]) for k in (i, j)]
            contrasts.append(str(values[0] - values[1]))
    return {
        "id": case["id"],
        "question": case["question"],
        "input": task.messages(case)[1]["content"],
        "target": target,
        "selected": selected,
        "contrasts": contrasts,
        "answers": {seed: {arm: _answer(case, records[arm, case["id"], seed]) for arm in arms} for seed in run.SEEDS},
    }


def build(root, files):
    frozen = report.MANIFEST.read_bytes()
    if (root / "panels.json").read_bytes() != frozen:
        raise ValueError("Wrong frozen manifest")
    manifest = json.loads(frozen)
    models, archives, records = report._load(root, manifest, files)
    arms = [arm for arm in ARMS if arm in models]
    cases = list(map(json.loads, (root / "unseen.jsonl").read_bytes().splitlines()))
    if len(arms) != len(models) or len(cases) != 144 or panels.digest(cases) != manifest["unseen"]["sha256"]:
        raise ValueError("Unexpected models or holdout")
    pairs = {}
    for case in cases:
        pair = pairs.setdefault(case["pair"], {"family": case["family"], "rows": case["rows"], "requests": []})
        if pair["rows"] != case["rows"] or pair["family"] != case["family"]:
            raise ValueError("Changed evidence within pair")
        pair["requests"].append(_request(case, records["unseen", "table"], arms))
    if len(pairs) != 72 or any(len(pair["requests"]) != 2 for pair in pairs.values()):
        raise ValueError("Incomplete synthetic pairs")
    return {
        "arms": arms,
        "models": models,
        "seeds": run.SEEDS,
        "system": task.SYSTEM,
        "pairs": list(pairs.values()),
        "manifest_sha256": sha256(frozen).hexdigest(),
        "archives_sha256": [a["sha256"] for a in archives],
    }


def export(root, output, files):
    data = json.dumps(build(root, files), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    with output.open("x") as stream:
        stream.write("const TABLE_STUDY = " + data.replace("<", "\\u003c") + ";\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("files", nargs="+", type=Path)
    export(**vars(parser.parse_args()))
