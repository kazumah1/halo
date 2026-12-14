"""Regression checks for the no-inference overlap audit."""

import json

import pytest

from projects.eeg.lab import overlap
from projects.eeg.lab.panels import digest
from projects.eeg.lab.synthesis import examples
from projects.eeg.lab.task import encode


def _case():
    return {
        "id": "a",
        "family": "erp",
        "question": "First minus second please",
        "rows": [
            {"condition": label, "site": site, "feature": "P3", "n": 5, "value": 1.0}
            for site in ("Pz", "Cz")
            for label in ("x", "y")
        ],
        "first": "x",
        "second": "y",
        "sites": ["Pz", "Cz"],
        "feature": "P3",
        "minimum": 4,
        "margin": 0.5,
    }


def test_reordering_preserves_unordered_matches_and_site_plan_but_direction_matters():
    a = _case()
    b = dict(a, id="b", rows=a["rows"][::-1], sites=["Cz", "Pz"], question=a["question"].upper())
    c = dict(a, id="c", first="y", second="x")
    ref = overlap._keys(a)
    outcome = overlap.compare([overlap._keys(b), overlap._keys(c)], [ref, ref])
    assert outcome["exact"] == {
        "input": 1,
        "question": 2,
        "table_ordered": 1,
        "table_unordered": 2,
        "input_unordered": 2,
        "plan": 1,
    }
    assert outcome["jaccard"]["rows"]["at_or_above"] == 2


def test_screen_includes_boundary_and_ignores_shared_headers():
    a = _case()
    extra = dict(a["rows"][0], value=2)
    b = dict(a, id="b", question=a["question"] + " here", rows=[*a["rows"], extra])
    c = dict(a, id="c", question=a["question"] + " over here", rows=[*b["rows"], dict(extra, n=1)])
    result = overlap.compare([overlap._keys(b), overlap._keys(c)], [overlap._keys(a)])
    for metric in ("words", "rows"):
        assert result["jaccard"][metric] == {"at_or_above": 1, "max": 0.8, "example_ids": ["b", "a"]}
    assert result["exact"]["table_unordered"] == 0


def test_exact_table_checks_preserve_multiplicity():
    a = _case()
    b = dict(a, rows=[*a["rows"], a["rows"][0]])
    hits = overlap.compare([overlap._keys(b)], [overlap._keys(a)])
    assert hits["exact"]["input_unordered"] == hits["exact"]["table_unordered"] == 0
    assert hits["jaccard"]["rows"]["max"] == 1


def test_manifest_includes_new_panels_excludes_controls_and_separates_development(tmp_path):
    case = next(c for split, c, _ in examples() if split == "validation")
    item = dict(case, family="mu", id="pilot")
    manifest = {"synthetic": {}, "blind": {}, "motor": {"n": 1, "sha256": digest([item])}}
    (tmp_path / "panels.json").write_text(json.dumps(manifest))
    data = tmp_path / "motor.jsonl"
    data.write_text(encode(item) + "\n")
    report = overlap.audit(tmp_path)
    assert list(report["panels"]) == ["motor"]
    assert report["excluded_plan_controls"] == ["blind", "synthetic"]
    group = report["panels"]["motor"]["families"]["mu"]
    assert group["validation"]["exact"]["input"] == 1
    assert group["train"]["exact"]["input"] == 0
    data.write_text(encode(dict(item, id="changed")) + "\n")
    with pytest.raises(ValueError, match="Panel mismatch"):
        overlap.audit(tmp_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
