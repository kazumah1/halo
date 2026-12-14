import json
from collections import Counter

import pytest

from projects.eeg.lab import preference_study as study


def test_preference_sources_and_fresh_design():
    assert study.freeze() == json.loads(study.LOCK.read_bytes())
    rows = list(study.preferences())
    assert Counter(r["kind"] for r in rows) == dict.fromkeys(("direction", "site", "measure", "count"), 48)
    train = [chat for split, _, chat in study.program_varied.examples() if split == "train"][:192]
    assert [row["prompt"] + [{"role": "assistant", "content": row["chosen"]}] for row in rows] == train
    assert all(r["chosen"] != r["rejected"] for r in rows)
    assert len(study.requests()) == 768


def test_preferences_score_nested_controls(tmp_path):
    for arm in ["sft", "half", "dpo"]:
        with (tmp_path / (arm + ".jsonl")).open("w") as f:
            for k, _ in study.requests():
                if arm == "sft" or k["arm"] == "varied":
                    f.write(json.dumps(k | {"finish": "stop", "text": ""}) + "\n")
    report = study.score(tmp_path)
    assert report["arms"]["dpo"]["pairs"] == 96
    assert report["against_sft"]["dpo"]["complete"]["delta"] == 0
    assert report["general"]["half"]["order"]["total"] == 48
    assert report["by_writer"]["heldwriter"]["base"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
