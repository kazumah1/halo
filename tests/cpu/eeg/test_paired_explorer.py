"""Check the offline replay against a full fixture of pinned requests, without grading SQL."""

import json
import sqlite3
from hashlib import sha256

import pytest

from projects.eeg.lab import epoch_tasks, paired_explorer, paired_study, paired_tasks, task

SAMPLE = "SELECT '</script><img>\u2028'\n"


def _fixture(root, name, jobs):
    path = root / name / "results" / "answers.jsonl"
    path.parent.mkdir(parents=True)
    outcomes = {}
    with path.open("w") as stream:
        for meta, _ in jobs:
            arm, key, rep = meta["arm"], meta["id"], meta["repetition"]
            text = f"{name}/{arm}/{key} {SAMPLE}" if rep == 1 else "omitted"
            status = ("reverse", "length", "miss")[rep - 1]
            outcomes.setdefault(arm, {}).setdefault(key, []).append(status)
            finish = "length" if status == "length" else "stop"
            stream.write(task.encode(meta | {"text": text, "finish": finish}) + "\n")
    report = {"sha256": sha256(path.read_bytes()).hexdigest(), "outcomes": outcomes}
    (root / f"{name}.json").write_text(task.encode(report))
    return path, report


def test_locked_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: pytest.fail("SQL execution in replay"))
    jobs = paired_study.requests()
    _fixture(tmp_path, "previous", paired_study.requests("base")[:704] + jobs)
    _fixture(tmp_path, "balanced", jobs)
    _fixture(tmp_path, "bare", jobs)
    text = paired_explorer.script(tmp_path)
    assert "<" not in text and "omitted" not in text and len(text.encode()) < 10_000_000
    obj = json.loads(text.removeprefix("window.PAIRED=").removesuffix(";\n"))
    assert obj["results"].keys() == obj["sql"].keys() == {"untuned", "previous", "balanced", "bare"}
    assert len(obj["cases"]) == 32
    for i, item in enumerate(obj["cases"]):
        spec, prompt = paired_study.design()[f"{i}-person-0-bare"]
        assert prompt == paired_tasks.prompt(spec, item["question"], [])
        assert paired_study.design()[f"{i}-person-1-bare"][1].endswith(item["reverse"])
        expected = epoch_tasks.reference(spec, paired_study.tables(i)[0])
        assert item["people"] == [{"id": k, "d": v} for k, v in expected.items()]
        for report in paired_tasks.REPORTS:
            _, question = paired_study.design()[f"{i}-{report}-0-aligned"]
            assert item["question"] + " " + item["requests"][report] in question
    for model, answers in obj["sql"].items():
        source = "previous/base" if model == "untuned" else f"{model}/varied"
        assert answers.keys() == paired_study.design().keys()
        for key, answer in answers.items():
            assert answer == f"{source}/{key} {SAMPLE}"
            statuses = ["reverse"] if model == "untuned" else ["reverse", "length", "miss"]
            assert obj["results"][model][key] == statuses


def test_reject_changed_archive_or_scores(tmp_path):
    jobs = paired_study.requests()
    path, report = _fixture(tmp_path, "bare", jobs)
    scores = tmp_path / "bare.json"
    report["outcomes"]["varied"][jobs[0][0]["id"]][1] = "ok"
    scores.write_text(task.encode(report))
    with pytest.raises(ValueError, match="Inconsistent response"):
        list(paired_explorer._archive(tmp_path, "bare", jobs))
    path.write_text(path.read_text().replace(jobs[0][0]["request_sha256"], "changed", 1))
    with pytest.raises(ValueError, match="digest mismatch"):
        list(paired_explorer._archive(tmp_path, "bare", jobs))
    report["sha256"] = sha256(path.read_bytes()).hexdigest()
    scores.write_text(task.encode(report))
    with pytest.raises(ValueError, match="Response key mismatch"):
        list(paired_explorer._archive(tmp_path, "bare", jobs))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
