"""Integrity checks for the follow-up and greedy replication. No model server or SQL needed."""

import json

import pytest

from projects.eeg.lab import ministral_eval as small
from projects.eeg.lab import program_transfer as varied


def test_paired_schema_inventory_contains_distractors_without_answer():
    a, b, *_ = varied.program_blind.cases(varied.SEED)
    assert a["pair"] == b["pair"]
    for c in (a, b):
        plain = varied.chat(c, "plain")
        edited = varied.chat(c, "dictionary")
        assert edited[:-1] == plain[:-1]
        prefix = plain[-1]["content"] + "\nAll stored labels in this table: "
        assert json.loads(edited[-1]["content"].removeprefix(prefix)) == {
            key: sorted(c[key]) for key in ("conditions", "features", "sites")
        }
        assert len(varied.chat(c, "plain", True)) == 4
    assert (
        varied.chat(a, "dictionary")[-1]["content"].split("table: ")[-1]
        == varied.chat(b, "dictionary")[-1]["content"].split("table: ")[-1]
    )


def test_synthetic_only_control_requests():
    jobs = list(varied.hosted())
    assert len(jobs) == 192
    assert all(meta["id"].startswith("named-485316-") and meta["repetition"] == 1 for meta, _ in jobs)
    assert varied.task.fingerprint(jobs) == json.loads(varied.LOCK.read_bytes())["hosted"]


def test_followup_refuses_identical_or_unlocked_adapters(tmp_path):
    alias = "eeg-sft-" + "f" * 64
    for second in (alias, "unverified"):
        with pytest.raises(ValueError, match="distinct checkpoint"):
            next(varied.jobs(tmp_path, alias, second, "plain"))


def test_greedy_replication_hashes_prompt_and_template(monkeypatch, tmp_path):
    case = next(varied.program_blind.cases(varied.SEED))
    monkeypatch.setattr(varied, "design", lambda root, seed: [case])
    monkeypatch.setattr(varied, "lock", lambda root: json.loads(varied.LOCK.read_bytes()))
    jobs = list(small.requests(tmp_path))
    assert len(jobs) == 6
    assert all(not body["do_sample"] and body["max_new_tokens"] == 768 for _, body in jobs)
    assert jobs[0][1] == jobs[4][1]
    assert jobs[0][1] != jobs[2][1]
    bad = tmp_path / "edited.jsonl"
    bad.write_text(varied.task.encode(jobs[0][0] | {"mode": "dictionary"}) + "\n")
    with pytest.raises(ValueError, match="Response key mismatch"):
        next(varied.program_run.verify(bad, jobs))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
