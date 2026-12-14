"""Post-result reporting sensitivity. Reuse only unchanged per-person answers. Grade offline."""

import json
import sys
from pathlib import Path

from projects.eeg.lab import (
    frontier,
    ministral_confirm,
    program_run,
    task,
    unified_controls,
    unified_hosted,
    unified_judge,
    unified_panel,
)

LOCK = Path(__file__).with_name("unified_clarity_lock.json")
REMINDER = (
    "\nFinal output for this cohort request: return one row with the count of complete pairs, "
    "the mean difference, then the requested statistic (both endpoints for an interval), "
    "in that order. Do not output per-person rows."
)


def requests():
    jobs = []
    for arm in ("base", "varied", *frontier.MODELS):
        for key, body in unified_panel.requests():
            i, report, _, _ = key["id"].split("-")
            if int(i) >= 16 or body["seed"] != 1042 or report == "person":
                continue
            messages = [{"role": "user", "content": body["messages"][0]["content"] + REMINDER}]
            if arm in frontier.MODELS:
                payload = frontier.payload(arm, messages) | {"max_tokens": 768}
                meta = program_run.key(key, arm, 1, payload)
            else:
                payload = body | {"messages": messages}
                meta = program_run.key(key, arm, 1, payload) | {"group": "sql"}
            jobs.append((meta, payload))
    return jobs


def checked():
    jobs = requests()
    if len(jobs) != 384 or task.fingerprint(jobs) != json.loads(LOCK.read_bytes()):
        raise ValueError("Changed follow-up panel")
    return jobs


def score(data, answers):
    from projects.eeg.lab import program_score  # noqa: PLC0415

    jobs = checked()
    hosted = unified_hosted.requests()
    originals = {
        "base": (data / "controls/base.jsonl", unified_controls.requests("base")),
        "varied": (data / "fresh/train42.jsonl", unified_panel.requests()),
        **{
            arm: (data / "hosted" / (arm.split("/")[0] + ".jsonl"), [x for x in hosted if x[0]["arm"] == arm])
            for arm in frontier.MODELS
        },
    }
    out = {}
    for arm, (path, original) in originals.items():
        prior = {
            row["id"]: row
            for row in program_run.verify(path, original)
            if row["repetition"] == 1 and int(row["id"].split("-")[0]) < 16
        }
        update = {row["id"]: row for row in program_run.verify(answers, jobs) if row["arm"] == arm}
        if len(prior) != 192 or set(update) != {key for key in prior if "-person-" not in key}:
            raise ValueError("Unpaired prompt")
        if arm in frontier.MODELS and any(
            row["usage"]["is_byok"] or not row["model"].startswith(arm) for row in update.values()
        ):
            raise ValueError("Wrong model route")
        out[arm] = {}
        for condition, rows in (("original", prior), ("reminder", prior | update)):
            passed = []
            for key, row in rows.items():
                i, report, direction, _ = key.split("-")
                sql = program_score._strip(row["text"])
                if row["finish"] == "stop" and unified_panel.grade(int(i), report, direction, sql) == "ok":
                    passed.append(key)
            out[arm][condition] = {
                "complete": [i for i in range(16) if sum(k.startswith(f"{i}-") for k in passed) == 12],
                "correct": len(passed),
                "person": sum("-person-" in k for k in passed),
                "cohort": sum("-person-" not in k for k in passed),
            }
    return out


if __name__ == "__main__":
    if sys.argv[1] == "generate":
        folder = Path(sys.argv[2])
        ministral_confirm.generate(
            folder / "adapter",
            Path(sys.argv[3]),
            requests=checked()[:192],
            retrained_sha256=unified_judge._weights(folder, False),
        )
    elif sys.argv[1] == "score":
        sys.stdout.write(json.dumps(score(Path(sys.argv[2]), Path(sys.argv[3])), indent=2) + "\n")
    else:
        raise ValueError("Choose generate or score")
