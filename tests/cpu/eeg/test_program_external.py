"""Cohort assembly and frozen-protocol selection with small artificial measurements."""

from hashlib import sha256
from itertools import batched, product

import pytest

from projects.eeg.lab import program_external


def _fixture(panel):
    conditions, sites, features = {
        "visual": (("target", "standard"), ("Cz", "Pz", "Fz"), ("300-600ms", "100-200ms")),
        "auditory": (("rare", "frequent"), ("Fz", "FC1", "FC2"), ("125-225ms", "250-350ms")),
        "motor": (("left", "right"), ("C3", "C4", "Cz"), ("8-13Hz", "15-25Hz")),
    }[panel]
    for slot in range(24):
        rows = [
            {
                "condition": c,
                "site": s,
                "feature": f,
                "value": slot / 10 if slot else None,
                "n": slot,
            }
            for c, s, f in product(conditions, sites, features)
        ]
        for arm in (0, 1):
            if panel == "visual":
                region = ["Cz", "Pz"] if arm else ["Pz"]
            elif panel == "auditory":
                region = ["Fz"] if slot % 2 else ["FC1", "FC2"]
            else:
                region = [sites[slot // 2 % 2]] if arm else ["C3", "C4"]
            first = arm if panel == "auditory" else slot % 2
            yield {
                "rows": rows,
                "question": "old wording",
                "first": conditions[first],
                "second": conditions[1 - first],
                "sites": region,
                "feature": features[0],
                "minimum": 10 + slot // (4 if panel == "motor" else 2),
                "margin": 0.5,
            }


def test_cohort_assembly(monkeypatch, tmp_path):
    monkeypatch.setattr(program_external, "_read", lambda path, digest: list(_fixture(path.stem)))
    cases = list(program_external.cases(tmp_path))
    assert cases == list(program_external.cases(tmp_path))
    assert len(cases) == len({r["id"] for r in cases}) == len({r["question"] for r in cases}) == 120
    assert len({(r["first"], tuple(r["selected"]), r["feature"], r["minimum"], r["margin"]) for r in cases}) == 120
    for a, b in batched(cases, 2):
        assert a["rows"] == b["rows"] and a["pair"] == b["pair"]
        assert a["minimum"] == b["minimum"] and a["margin"] == b["margin"]
        if "auditory" in a["pair"]:
            assert (a["first"], a["second"]) == (b["second"], b["first"])
            assert a["selected"] == b["selected"]
        else:
            assert (a["first"], a["second"]) == (b["first"], b["second"])
            assert a["selected"] != b["selected"]
        if "motor" in a["pair"]:
            assert a["selected"] == ["C3"] and b["selected"] == ["C4"]

    subjects = [f"S{i:02d}" for i in range(1, 25)]
    for r in cases:
        rows = r["rows"]
        assert len(rows) == 288
        assert {tuple(row[:4]) for row in rows} == set(product(subjects, r["conditions"], r["sites"], r["features"]))
        assert {n for *_, n, value in rows} == set(range(24))
        assert all(value == (n / 10 if n else None) for *_, n, value in rows)
        assert not any(s in r["question"] for s in [*subjects, "old wording"])
        for label in [*r["selected"], r["feature"], r["first"], r["second"], str(r["minimum"]), r["margin"]]:
            assert label in r["question"]


def test_canonical_hash_allows_reformatting_only(tmp_path):
    path = tmp_path / "panel.jsonl"
    digest = sha256(b'{"a": 1, "b": 2}\n').hexdigest()
    path.write_text('{"b":2,"a":1}\n')
    assert program_external._read(path, digest) == [{"a": 1, "b": 2}]
    path.write_text('{"b":2,"a":3}\n')
    with pytest.raises(ValueError, match="frozen EEG panel"):
        program_external._read(path, digest)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
