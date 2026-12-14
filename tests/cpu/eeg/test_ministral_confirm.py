import json
from collections import Counter

import pytest

from projects.eeg.lab import ministral_confirm as study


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
