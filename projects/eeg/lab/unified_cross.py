"""Post-result wording diagnostic on the primary fit. Score only in offline isolation."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from projects.eeg.lab import ministral_confirm, program_run, program_score, task, unified_panel

LOCK = Path(__file__).with_name("unified_cross_lock.json")


def requests():
    voice = json.loads(unified_panel.VOICE.read_bytes())
    scenarios = [g[0] for g in unified_panel.clusters()]
    if scenarios != list(range(16)):
        raise ValueError("Expected one of every original wording")
    source = []
    for meta, raw in unified_panel.requests():
        i, _, d, _ = meta["id"].split("-")
        if int(i) in scenarios and raw["seed"] == 1042:
            source.append((meta["id"], raw, voice[int(i)], "backward" if int(d) else "forward"))
    jobs = []
    for j in scenarios:
        form = voice[j]
        for name, raw, row, direction in source:
            clause = form[direction].replace(form["first"], row["first"]).replace(form["second"], row["second"])
            question = raw["messages"][0]["content"]
            if question.count(row[direction]) != 1 or clause.index(row["first"]) >= clause.index(row["second"]):
                raise ValueError("Unexpected sign instruction")
            body = raw | {"messages": [{"role": "user", "content": question.replace(row[direction], clause)}]}
            key = program_run.key({"id": f"{j}-{name}"}, "varied", 1, body)
            jobs.append((key | {"group": "sql"}, body))
    return jobs


def score(path):
    blocks = defaultdict(dict)
    summary = defaultdict(Counter)
    for row in program_run.verify(path, requests()):
        j, i, report, d, o = row["id"].split("-")
        status = "length"
        if row["finish"] == "stop":
            status = unified_panel.grade(int(i), report, d, program_score._strip(row["text"]))
        blocks[int(j), int(i)][report, d, o] = status
        summary[int(j)].update([status, "backward_" + status if d == "1" else "forward_" + status])
    if len(blocks) != 256:
        raise ValueError("Incomplete crossing")
    matrix = [[0] * 16 for _ in range(16)]
    for (j, i), statuses in blocks.items():
        if len(statuses) != 12:
            raise ValueError("Incomplete scenario")
        matrix[j][i] = int(all(v == "ok" for v in statuses.values()))
        summary[j]["complete"] += matrix[j][i]
        for (report, d, o), status in statuses.items():
            if o == "0" and status != statuses[report, d, "1"]:
                summary[j]["switched"] += 1
    return {"by_phrase": dict(summary), "matrix": matrix, "complete": sum(map(sum, matrix))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "score"))
    parser.add_argument("answers", type=Path)
    parser.add_argument("--serving", type=Path)
    args = parser.parse_args()
    jobs = requests()
    if unified_panel.freeze() != json.loads(unified_panel.LOCK.read_bytes()) or task.fingerprint(jobs) != json.loads(
        LOCK.read_bytes()
    ):
        raise ValueError("Unexpected diagnostic inputs")
    if args.action == "generate":
        ministral_confirm.generate(
            args.serving / "adapter",
            args.answers,
            requests=jobs,
            retrained_sha256="bbfc97cd29ee6b5527f56dadaac1a3d68ee49ae7c3bda116f7e994b28227b9c6",
        )
    else:
        sys.stdout.write(task.encode(score(args.answers)) + "\n")
