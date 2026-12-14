"""One synthetic-only hosted pass over one scenario per wording pair. Score offline only."""

import json
import sys
from pathlib import Path

from projects.eeg.lab import frontier, program_run, task, unified_panel

LOCK = Path(__file__).with_name("unified_hosted_lock.json")


def requests():
    if unified_panel.freeze() != json.loads(unified_panel.LOCK.read_bytes()):
        raise ValueError("Unexpected study")
    indices = [g[0] for g in unified_panel.clusters()]
    if indices != list(range(16)):
        raise ValueError("Unexpected wording groups")
    jobs = []
    for key, raw in unified_panel.requests():
        if raw["seed"] == 1042 and int(key["id"].split("-")[0]) in indices:
            for model in frontier.MODELS:
                body = frontier.payload(model, raw["messages"]) | {"max_tokens": 768}
                jobs.append((program_run.key(key, model, 1, body), body))
    if len(jobs) != 384:
        raise ValueError("Unexpected request count")
    return jobs


def score(root):
    jobs = requests()
    if task.fingerprint(jobs) != json.loads(LOCK.read_bytes()):
        raise ValueError("Different hosted inputs")
    out = {}
    for model in frontier.MODELS:
        expected = [item for item in jobs if item[0]["arm"] == model]
        path = root / (model.split("/")[0] + ".jsonl")
        rows = list(program_run.verify(path, expected))
        if any(r["usage"]["is_byok"] or not r["model"].startswith(model) for r in rows):
            raise ValueError("Route mismatch")
        report = unified_panel.score(path, expected=expected)
        out[model] = {
            "sha256": report["sha256"],
            "scores": report["scores"],
            "scenario_pass": report["per_scenario"][:16],
            "cost": sum(row["usage"]["cost"] for row in rows),
        }
    return out


if __name__ == "__main__":
    sys.stdout.write(json.dumps(score(Path(sys.argv[1])), indent=2, sort_keys=True) + "\n")
