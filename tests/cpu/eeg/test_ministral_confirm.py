import json
from collections import Counter

import pytest

from projects.eeg.lab import ministral_confirm as study
from projects.eeg.lab import ministral_hosted, ministral_instructions


def test_confirm_design_is_frozen():
    pairs, general = study.design()
    assert study.lock() == json.loads(study.LOCK.read_bytes())
    assert len(general) == len({c["id"] for c in general}) == 48
    assert Counter(edit for edit, _, _ in pairs.values()) == dict.fromkeys(study.program_score.EDITS.values(), 8)
    jobs = list(study.jobs(pairs, general))
    assert len({(m["arm"], m["repetition"], m["id"]) for m, _ in jobs}) == len(jobs) == 864
    for meta, body in jobs:
        assert body["seed"] == study.run.SEEDS[meta["repetition"] - 1]
        assert study.task.fingerprint(body) == meta["request_sha256"]
        assert body["messages"][-1]["role"] == "user"
        assert set(body) == {
            "messages",
            "model",
            "revision",
            "max_new_tokens",
            "seed",
            "temperature",
            "top_k",
            "top_p",
            "do_sample",
        }


def test_confirm_incomplete_and_mismatched(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text("")
    with pytest.raises(ValueError):
        study.score(path)
    key, _ = next(study.jobs(*study.design()))
    path.write_text(json.dumps(key | {"repetition": 2}))
    with pytest.raises(ValueError, match="Response key mismatch"):
        study.score(path)


def test_instruction_requests_and_grades(tmp_path):
    cases, jobs = ministral_instructions.design()
    assert study.task.fingerprint([cases, jobs]) == json.loads(ministral_instructions.LOCK.read_bytes())["sha256"]
    assert len(jobs) == 288
    targets = {c["id"]: c["target"] for c in cases}
    assert len(targets) == 48
    path = tmp_path / "screen.jsonl"
    with path.open("x") as stream:
        for key, _ in jobs:
            reply = targets[key["id"]] if key["arm"] == "base" else ""
            stream.write(json.dumps(key | {"text": reply}) + "\n")
    report = ministral_instructions.score(path)
    assert report["overall"] == {"base": 144, "varied": 0, "gained": 0, "lost": 48, "trials": 144}
    assert report["ci95"] == [-1.0, -1.0]


def test_hosted_comparison_uses_only_the_same_synthetic_sql_prompts():
    local = {
        k["id"]: body["messages"]
        for k, body in study.jobs(*study.design())
        if k["arm"] == "base" and k["repetition"] == 1 and k["group"] == "sql"
    }
    jobs = ministral_hosted.requests()
    assert len(jobs) == 128
    assert Counter(key["id"] for key, _ in jobs) == dict.fromkeys(local, 2)
    for key, body in jobs:
        assert body["messages"] == local[key["id"]]
        assert body["max_tokens"] == 768
        assert body["provider"]["zdr"] and body["provider"]["data_collection"] == "deny"
        assert not body["provider"]["allow_fallbacks"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
