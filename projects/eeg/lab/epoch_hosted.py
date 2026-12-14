"""Compare archived one-pass responses on synthetic trial requests in the offline grader."""

import json
import sys
from pathlib import Path

from projects.eeg.lab import epoch_study as study
from projects.eeg.lab import frontier, program_run, task


def requests():
    _, _, local = study.locked()
    jobs = []
    for model in frontier.MODELS:
        for key, original in local:
            if key["arm"] == "base":
                body = frontier.payload(model, original["messages"]) | {"max_tokens": 768}
                jobs.append((program_run.key(key, model, 1, body), body))
    return jobs


def score(path):
    jobs = requests()
    if task.fingerprint(jobs) != study.LOCK.with_name("epoch-hosted.sha256").read_text().strip():
        raise ValueError("Hosted inputs changed")
    for row in program_run.verify(path, jobs):
        if row["usage"]["is_byok"] or not row["model"].startswith(row["arm"]):
            raise ValueError("Unexpected route")
    return study.score(path, hosted_requests=jobs)


if __name__ == "__main__":
    sys.stdout.write(json.dumps(score(Path(sys.argv[1])), indent=2, sort_keys=True) + "\n")
