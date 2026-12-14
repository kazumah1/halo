"""Build the offline paired replay from locked requests and previously scored responses. Never run model SQL."""

import argparse
import json
import sys
from hashlib import file_digest
from pathlib import Path

from projects.eeg.lab import epoch_tasks, paired_study, paired_tasks, program_run, run, task


def _cases():
    voice = json.loads(Path(__file__).with_name("paired_voice.json").read_bytes())
    reports = json.loads(Path(__file__).with_name("paired_reports.json").read_bytes())
    for i, item in enumerate(voice):
        spec = paired_study.design()[f"{i}-person-0-bare"][0]
        differences = epoch_tasks.reference(spec, paired_study.tables(i)[0])
        yield item | {
            "requests": {k: reports[k][i % 8] for k in paired_tasks.REPORTS},
            "people": [{"id": pid, "d": value} for pid, value in differences.items()],
        }


def _archive(root, name, jobs):
    path = root / name / "results" / "answers.jsonl"
    report = json.loads((root / f"{name}.json").read_bytes(), object_pairs_hook=task.unique_object)
    with path.open("rb") as stream:
        if report["sha256"] != file_digest(stream, "sha256").hexdigest():
            raise ValueError(f"Score digest mismatch for {name}")
    outcomes = report["outcomes"]
    if outcomes.keys() != {key["arm"] for key, _ in jobs}:
        raise ValueError(f"Unexpected arms for {name}")
    sql = {arm: {} for arm in outcomes}
    for arm, panel in outcomes.items():
        repeats = 1 if arm == "base" else len(run.SEEDS)
        if panel.keys() != paired_study.design().keys() or any(
            not isinstance(row, list) or len(row) != repeats for row in panel.values()
        ):
            raise ValueError(f"Incomplete scores for {name}/{arm}")
    for row in program_run.verify(path, jobs):
        arm, key, rep = row["arm"], row["id"], row["repetition"]
        status = outcomes[arm][key][rep - 1]
        if (
            not isinstance(row["text"], str)
            or row["finish"] not in ("stop", "length")
            or status not in ("ok", "reverse", "miss", "length")
            or (status == "length") != (row["finish"] == "length")
        ):
            raise ValueError(f"Inconsistent response for {name}/{arm}/{key}/{rep}")
        if rep == 1:
            sql[arm][key] = row["text"]
    for arm, panel in outcomes.items():
        yield "untuned" if arm == "base" else name, panel, sql[arm]


def build(root):
    paired_study.locked()
    jobs = paired_study.requests()
    floor = paired_study.requests("base")[: len(paired_study.design())]
    results, sql = {}, {}
    for name in ("previous", "balanced", "bare"):
        expected = floor + jobs if name == "previous" else jobs
        for model, panel, samples in _archive(root, name, expected):
            results[model] = panel
            sql[model] = samples
    return {"cases": list(_cases()), "results": results, "sql": sql}


def script(root):
    data = json.dumps(build(root), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    text = "window.PAIRED=" + data.replace("<", "\\u003c") + ";\n"
    if len(text) >= 10_000_000:
        raise ValueError("Paired replay must be smaller than 10 MB")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    sys.stdout.write(script(parser.parse_args().root))
