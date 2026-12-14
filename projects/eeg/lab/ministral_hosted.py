"""One hosted pass per model on the synthetic SQL confirmation. Grade only in offline Docker."""

import json
import sys
from pathlib import Path

from projects.eeg.lab import frontier
from projects.eeg.lab import ministral_confirm as study

LOCK = study.LOCK.with_name("hosted-confirm-lock.json")


def hosted():
    if study.lock() != json.loads(study.LOCK.read_bytes()):
        raise ValueError("Confirmation study changed")
    pairs, _ = study.design()
    for model in frontier.MODELS:
        for case in study.notes_study.cases(pairs):
            chat = study.study.chat(case, "dictionary")
            body = frontier.payload(model, chat) | {"max_tokens": study.program_run.CAP}
            yield study.program_run.key(case, model, 1, body), body


def requests():
    items = list(hosted())
    if study.task.fingerprint(items) != json.loads(LOCK.read_bytes())["hosted"]:
        raise ValueError("Hosted requests changed")
    return items


def score(path):
    pairs, _ = study.design()
    runs = {model: {} for model in frontier.MODELS}
    for row in study.program_run.verify(path, requests()):
        if row["usage"]["is_byok"] or not row["model"].startswith(row["arm"]):
            raise ValueError("Unexpected model or billing")
        runs[row["arm"]][row["id"]] = row
    cache = {}
    return {
        model: {
            mode: study.program_score._arm(pairs, {1: rows}, fence, cache)[0]
            for mode, fence in (("primary", True), ("raw", False))
        }
        for model, rows in runs.items()
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(score(Path(sys.argv[1])), indent=2, sort_keys=True) + "\n")
