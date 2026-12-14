"""The diagonal must repeat exactly the original requests. Other cells only replace the clause."""

import json

import pytest

from projects.eeg.lab import task, unified_cross, unified_panel


def test_crossed_phrases():
    jobs = unified_cross.requests()
    assert len(jobs) == len({k["id"] for k, _ in jobs}) == 3072
    assert task.fingerprint(jobs) == json.loads(unified_cross.LOCK.read_bytes())
    original = {k["id"]: b for k, b in unified_panel.requests() if b["seed"] == 1042}
    voice = json.loads(unified_panel.VOICE.read_bytes())
    for key, body in jobs:
        phrase, name = key["id"].split("-", 1)
        i, _, d, _ = name.split("-")
        if i == phrase:
            assert body == original[name]
        row = voice[int(i)]
        left, right = original[name]["messages"][0]["content"].split(row["forward" if d == "0" else "backward"])
        actual = body["messages"][0]["content"]
        assert actual.startswith(left) and actual.endswith(right)
        clause = actual[len(left) : -len(right)]
        assert clause.count(row["first"]) == clause.count(row["second"]) == 1
        assert clause.index(row["first"]) < clause.index(row["second"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
