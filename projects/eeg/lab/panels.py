"""Build fixed, paired analysis requests and verify separation from the training corpus."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random

from projects.eeg.lab import holdout, plan_control
from projects.eeg.lab.synthesis import examples
from projects.eeg.lab.task import encode, fingerprint, messages, solve

DIGESTS = {
    "unseen": "0743266cd6e98e7091e6046fd2bbefd4873fcc03dd9f48d0b5fc86a63dd48c98",
    "visual": "925d3ec2fbc417eb6ee5513739733b39d0f0d6dbbbbca7dbc94d6173a2c7e7b5",
    "synthetic": "945350a40ef0c266d2d2a99d506ed5c3404a270613db47a7f2626c684b857a8c",
    "blind": "ab386eefab6c04df225e44e5c2974eef977b6bfef6a44ab3a28aac21362492d8",
}


def lemon(path):
    cases = []
    rng = Random(170301)
    for i, item in enumerate(json.loads(path.read_bytes())):
        rows = []
        for site, values in item["sites"].items():
            for state, record in values.items():
                for band, field in [("8-10Hz", "low_alpha_db"), ("10-12Hz", "high_alpha_db")]:
                    rows.append(
                        {
                            "site": site,
                            "condition": state,
                            "feature": band,
                            "n": record["clean_windows"],
                            "value": round(record[field], 1),
                        }
                    )
        rng.shuffle(rows)
        for j, feature in enumerate(("8-10Hz", "10-12Hz")):
            m = (0.5, 1, 2, 3)[i % 4]
            n = (10, 20, 30)[i // 4 % 3]
            q = (
                f"Estimate resting log power in {feature} at O1 and O2 in dB. Use eyes_closed as the reference "
                f"for eyes_open. Only proceed when each required estimate has at least {n} clean windows. "
                f"Use a tolerance of {m} dB on either side of zero."
            )
            cases.append(
                {
                    "id": f"rest-{i}-{j}",
                    "pair": f"rest-{i}",
                    "family": "alpha",
                    "question": q,
                    "rows": rows,
                    "first": "eyes_open",
                    "second": "eyes_closed",
                    "sites": ["O1", "O2"],
                    "feature": feature,
                    "minimum": n,
                    "margin": m,
                }
            )
    return cases


def digest(items):
    return sha256("".join(encode(i) + "\n" for i in items).encode()).hexdigest()


def training_index():
    prompts = set()
    tables = set()
    for _, case, _ in examples():
        prompts.add(case["question"].casefold())
        tables.add(fingerprint(sorted(encode(sorted(row.items())) for row in case["rows"])))
    return prompts, tables


def audit(items, name, training):
    expected = 144 if name == "unseen" else 48
    if (
        len(items) != expected
        or len({i["id"] for i in items}) != expected
        or set(Counter(i["pair"] for i in items).values()) != {2}
    ):
        raise ValueError("Incomplete panel")
    if name in ("synthetic", "blind"):
        return
    prompts, tables = training
    pairs = {}
    for item in items:
        ref = solve(item["rows"], item)
        if name == "unseen" and any(ref[k] != item["answer"][k] for k in ("failed", "decision", "difference")):
            raise ValueError("Independent oracle disagreement")
        if (
            item["question"].casefold() in prompts
            or fingerprint(sorted(encode(sorted(r.items())) for r in item["rows"])) in tables
        ):
            raise ValueError("Training overlap")
        if pairs.setdefault(item["pair"], item["rows"]) != item["rows"]:
            raise ValueError("Pair changes the evidence")
    if len({fingerprint(rows) for rows in pairs.values()}) != expected // 2:
        raise ValueError("Reused table")


def prepare(root, cohorts, sites, external):
    training = training_index()
    panels = {"unseen": holdout.cases(672041), "rest": lemon(sites)}
    for panel in ("synthetic", "blind"):
        panels[panel] = plan_control.cases(cohorts / panel / "pilot")
    for path in external:
        if path.stem in panels:
            raise ValueError("Duplicate panel")
        data = path.read_bytes()
        if path.stem == "visual" and sha256(data).hexdigest() != DIGESTS["visual"]:
            raise ValueError("Wrong visual file")
        panels[path.stem] = list(map(json.loads, data.splitlines()))
    root.mkdir(parents=True)
    stats = {}
    for name, items in panels.items():
        audit(items, name, training)
        if name in ("unseen", "synthetic", "blind") and digest(items) != DIGESTS[name]:
            raise ValueError(f"Wrong frozen panel: {name}")
        (root / (name + ".jsonl")).write_text("".join(encode(i) + "\n" for i in items))
        stats[name] = {"n": len(items), "sha256": digest(items)}
    (root / "panels.json").write_text(json.dumps(stats, indent=2) + "\n")


def requests_for(panel, items):
    if panel in ("synthetic", "blind"):
        for case in items:
            yield "plan", case, case["messages"]
    else:
        for variant in ["table", "check", "json"] if panel == "unseen" else ["table"]:
            for case in items:
                yield variant, case, messages(case, "json" if variant == "json" else "table", variant == "check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("root", "cohorts", "sites"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("external", nargs="+", type=Path)
    prepare(**vars(parser.parse_args()))
