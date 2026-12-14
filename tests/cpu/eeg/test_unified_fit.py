"""Run the training answer audit on simulated trial tables."""

import json
from collections import Counter

import pytest
import yaml

from projects.eeg.lab import epoch_tasks, paired_grade, unified_fit


def test_recipe_and_examples():
    assert unified_fit.freeze() == json.loads(unified_fit.LOCK.read_bytes())
    for seed in unified_fit.SEEDS:
        config = yaml.safe_load(unified_fit.recipe(seed).read_bytes())
        assert seed == config["seed"] == config["data_seed"]
        assert config["max_steps"] == config["save_steps"] == 768
    seen = {}
    counts = Counter()
    for i, (split, spec, chat) in enumerate(unified_fit.examples()):
        q = chat[0]["content"]
        a = chat[1]["content"]
        assert seen.setdefault(q, a) == a
        if spec["report"] == "other":
            counts["other"] += 1
            continue
        assert spec["first"] in q and spec["second"] in q
        assert not (spec["summary"] == "peak" and (spec["metric"] == "power" or spec["report"] == "interval"))
        # Keep exact ties exact, including for the strict positive fraction.
        table = [
            (p, c, h, n, round(b * 10) / 8, round(r * 10) / 8, z) for p, c, h, n, b, r, z in epoch_tasks.rows(spec, i)
        ]
        assert paired_grade.correct(a, spec, table)
        counts[split] += 1
    assert counts == {"train": 2816, "test": 64, "other": 256}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
