"""Generate one local results viewer in offline isolation. Only saved grading runs execute model SQL."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from projects.eeg.lab import (
    paired_replay,
    paired_tasks,
    program_run,
    program_score,
    unified_controls,
    unified_panel,
    unified_retention,
)

UI = paired_replay.DOC / "unified-ui"


def build(folder, controls):
    if unified_panel.freeze() != json.loads(unified_panel.LOCK.read_bytes()):
        raise ValueError("Unexpected test inputs")
    scores = unified_panel.compare(folder)
    if unified_controls.freeze() != json.loads(unified_controls.LOCK.read_bytes()):
        raise ValueError("Unexpected control inputs")
    strings = {}

    def key(text):
        return strings.setdefault(text, len(strings))

    cases = {}
    for name, (spec, prompt) in unified_panel.design().items():
        i, r, d, o = name.split("-")
        case = cases.setdefault(i, {"names": [], "questions": {}})
        if r != "person":
            case["report"] = r
        if d == o == "0":
            case["names"] = [spec["first"], spec["second"]]
        case["questions"][name] = {"prompt": key(prompt), "target": key(paired_tasks.gold(spec))}
    outputs = {}
    jobs = unified_panel.requests()
    for arm in (*unified_panel.ARMS, *unified_controls.ARMS):
        control = arm in unified_controls.ARMS
        path = (controls if control else folder) / (arm + ".jsonl")
        arm_jobs = unified_controls.requests(arm) if control else jobs
        if control:
            scores["arms"][arm] = unified_panel.score(path, expected=arm_jobs)
        counts = Counter()
        answers = {}
        for row in program_run.verify(path, arm_jobs):
            i, report, d, _ = row["id"].split("-")
            status = (
                unified_panel.grade(int(i), report, d, program_score._strip(row["text"]))
                if row["finish"] == "stop"
                else "length"
            )
            counts[status] += 1
            answers.setdefault(row["id"], []).append([status, key(row["text"])])
        expected = scores["arms"][arm]["scores"]["all"]
        if (
            len(answers) != 576
            or any(len(a) != 3 for a in answers.values())
            or any(n != expected[k] for k, n in counts.items())
        ):
            raise ValueError("Viewer does not match saved results")
        outputs[arm] = answers
    data = {"cases": cases, "outputs": outputs, "scores": scores, "strings": list(strings)}
    data["retention"] = unified_retention.compare(scores)
    data["examples"] = unified_controls.requests("base_demo")[0][1]["messages"][:-1]
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return (
        (UI / "template.html")
        .read_text()
        .replace("/*STYLES*/", (UI / "view.css").read_text())
        .replace("/*SCRIPT*/", (UI / "view.js").read_text())
        .replace("PAYLOAD_JSON", payload)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("controls", type=Path)
    args = parser.parse_args()
    sys.stdout.write(build(args.folder, args.controls))
