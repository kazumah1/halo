"""Fresh wording controls and synthetic oracle checks."""

import json

import pytest

from projects.eeg.lab import paired_syntax as study
from projects.eeg.lab import paired_tasks


def test_templates_preserve_training_targets():
    changed = 0
    names = set()
    for old, new in zip(paired_tasks.examples("balanced"), study.paired_syntax_fit.examples(), strict=True):
        assert old[:2] == new[:2] and old[2][1] == new[2][1]
        if old != new:
            changed += 1
            assert old[0] == "train"
        before, after = (x[2][0]["content"] for x in (old, new))
        assert before.split("\n\n", 1)[1].partition("\n")[2] == after.split("\n\n", 1)[1].partition("\n")[2]
        names.update([old[1]["first"], old[1]["second"]])
    assert changed == 800
    assert not any(s[k] in names for s, _ in study.design().values() for k in ("first", "second"))


def test_fresh_coverage():
    assert study.freeze() == json.loads(study.LOCK.read_bytes())
    assert len(study.requests()) == 768
    for key, (spec, _) in study.design().items():
        i, r, d, o = key.split("-")
        if o == "0":
            assert study._grade(int(i), r, d, paired_tasks.gold(spec)) == "ok"
            assert study._grade(int(i), r, d, paired_tasks.gold(paired_tasks.opposite(spec))) == "reverse"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
