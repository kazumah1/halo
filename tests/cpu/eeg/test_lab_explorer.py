"""Export only verified plain-table answers and display reference evidence in the original row order."""

import json
from decimal import Decimal

import pytest

from projects.eeg.lab import explorer, holdout, panels, report, run, task


def test_static_export_uses_verified_plain_table_rows_and_preserves_invalid_text(tmp_path, monkeypatch):
    cases = holdout.cases(672041)
    manifest = task.encode({"unseen": {"n": len(cases), "sha256": panels.digest(cases)}})
    pinned = tmp_path / "pin.json"
    pinned.write_text(manifest)
    monkeypatch.setattr(report, "MANIFEST", pinned)
    (tmp_path / "panels.json").write_text(manifest)
    (tmp_path / "unseen.jsonl").write_text("".join(task.encode(c) + "\n" for c in cases))
    aliases = {"direct": report.ALIASES["direct"], "base": report.ALIASES["base"]}
    refs = {c["id"]: task.encode(task.solve(c["rows"], c)) for c in cases}
    malformed = "bad </script><img>\n\u2028"
    records = []
    for key, _ in run.tasks(tmp_path, ["unseen"], aliases):
        text = refs[key["id"]] if key["arm"] == "direct" else malformed
        if key["variant"] != "table":
            text = "omitted variant"
        records.append(key | {"text": text, "finish": "stop", "usage": {}, "transport_retries": 0})
    header = {
        "panels": ["unseen"],
        "models": aliases,
        "sampling": run.SAMPLING,
        "seeds": run.SEEDS,
        "n": len(records),
    }
    source = tmp_path / "answers.jsonl"
    source.write_text("".join(task.encode(r) + "\n" for r in [header, *records]))
    script = tmp_path / "tables-data.js"
    explorer.export(tmp_path, script, [source])
    data = script.read_text()
    assert "<" not in data and "omitted variant" not in data
    exported = json.loads(data.removeprefix("const TABLE_STUDY = ").removesuffix(";\n"))
    assert exported["arms"] == ["base", "direct"]
    assert len(exported["pairs"]) == 72
    index = {c["id"]: c for c in cases}
    for pair in exported["pairs"]:
        assert len(pair["requests"]) == 2
        for q in pair["requests"]:
            case = index.pop(q["id"])
            assert pair["rows"] == case["rows"]
            assert q["input"] == task.messages(case)[1]["content"]
            assert q["target"] == task.solve(pair["rows"], case)
            for site, ids in zip(case["sites"], q["selected"], strict=True):
                for code, i in zip((case["first"], case["second"]), ids, strict=True):
                    row = pair["rows"][i - 1]
                    assert (row["site"], row["feature"], row["condition"]) == (site, case["feature"], code)
            if q["target"]["failed"]:
                assert q["contrasts"] == []
            else:
                assert sum(map(Decimal, q["contrasts"])) / 2 == task.number(q["target"]["difference"])
            for seed in run.SEEDS:
                answers = q["answers"][str(seed)]
                assert answers["direct"]["grade"]["solve"]
                assert answers["base"]["text"] == malformed
                assert not answers["base"]["grade"]["schema"]
    assert not index
    source.write_text(source.read_text().replace(records[0]["request_sha256"], "changed", 1))
    with pytest.raises(ValueError, match="Archive mismatch"):
        explorer.build(tmp_path, [source])


def test_display_preserves_exact_decimal_and_plan_errors():
    case = holdout.cases(672041)[0]
    target = task.solve(case["rows"], case)
    target["sites"] = target["sites"][::-1]
    text = task.encode(target | {"minimum": 2}).replace("-1.8", "-1.80000000000000000001")
    view = explorer._answer(case, {"text": text, "finish": "length"})
    assert view["wrong"] == ["minimum"]
    assert view["difference"] == "-1.80000000000000000001"
    assert not view["grade"]["difference"]
    assert view["grade"]["qc"] and view["grade"]["decision"]
    assert view["finish"] == "length"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
