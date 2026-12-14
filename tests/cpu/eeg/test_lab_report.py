"""Offline scoring with scripted answers only."""

from collections import defaultdict

import pytest

from projects.eeg.lab import holdout, panels, report, run, task

DIRECT = report.ALIASES["direct"]


def _header(models, n):
    return {"models": models, "panels": ["unseen"], "sampling": run.SAMPLING, "seeds": list(run.SEEDS), "n": n}


def _write(path, rows):
    path.write_text("".join(task.encode(row) + "\n" for row in rows))
    return path


def test_matched_archives_stratified_by_family(tmp_path, monkeypatch):
    items = holdout.cases(672041)
    manifest = {"unseen": {"n": len(items), "sha256": panels.digest(items)}}
    source = _write(tmp_path / "pinned.json", [manifest])
    monkeypatch.setattr(report, "MANIFEST", source)
    _write(tmp_path / "panels.json", [manifest])
    _write(tmp_path / "unseen.jsonl", items)
    targets = {c["id"]: task.encode(task.solve(c["rows"], c)) for c in items}
    files = []
    for arm, alias in [("base", "eeg-base"), ("direct", DIRECT)]:
        models = {arm: alias}
        rows = []
        for key, _ in run.tasks(tmp_path, ["unseen"], models):
            good = arm == "direct" and (key["variant"] != "table" or key["seed"] == run.SEEDS[0])
            out = targets[key["id"]] if good else "invalid"
            rows.append(
                key | {"text": out, "finish": "stop" if good else "length", "usage": {}, "transport_retries": 0}
            )
        files.append(_write(tmp_path / arm, [_header(models, len(rows)), *rows]))
    assert report.score(tmp_path, files[:1])["panels"]["unseen"]["table"]["comparisons"] == {}
    results = report.score(tmp_path, files)["panels"]["unseen"]
    assert results.keys() == {"table", "json", "check"}
    summary = results["table"]["arms"]["direct"]
    assert summary["finish"] == {"stop": 144, "length": 288}
    assert summary["requests"] == 432 and summary["pairs"] == 216
    assert summary["complete"] == 72 and summary["solve"] == summary["plan"] == 144
    assert summary["qc_failing"] == 36 and summary["failing"] == 108
    assert summary["difference_eligible"] == 108 and summary["eligible"] == 324
    assert summary["schema_errors"] == summary["parse_errors"] == 288
    assert {k: v["complete"] for k, v in summary["strata"].items()} == {"erp": 24, "alpha": 24, "mu": 24}
    assert results["json"]["arms"]["direct"]["complete"] == 216
    effect = results["table"]["comparisons"]["direct_minus_base"]["complete"]
    assert effect["delta"] == pytest.approx(1 / 3)
    assert effect["ci95"] == pytest.approx([1 / 3] * 2)
    assert effect["gained"] == 72 and effect["lost"] == 0
    with pytest.raises(ValueError, match="repeated"):
        report.score(tmp_path, [files[0], files[0]])
    rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(ValueError, match="Archive mismatch"):
        report.score(tmp_path, [_write(tmp_path / "shuffled", [_header(models, len(rows)), *rows])])
    _write(tmp_path / "panels.json", [{}])
    with pytest.raises(ValueError, match="manifest"):
        report.score(tmp_path, files)


@pytest.mark.parametrize(
    "changes",
    [
        {"sampling": dict(run.SAMPLING, top_p=0.95)},
        {"seeds": [1042, 1043]},
        {"panels": []},
        {"panels": ["unseen", "unseen"]},
        {"models": {"base": DIRECT}},
        {"models": {"direct": "eeg-sft-" + "f" * 64}},
        {"models": {"unknown": DIRECT}},
        {"models": {"direct": DIRECT, "ablation": DIRECT}},
        {"models": {}},
    ],
)
def test_reject_mismatched_headers(changes):
    with pytest.raises(ValueError):
        report._models(_header({"direct": DIRECT}, 1) | changes, ["unseen"], {})


def test_opposite_member_failures_do_not_complete_a_pair():
    a, b = holdout.cases(672041)[:2]
    assert a["pair"] == b["pair"]
    records = {}
    for index, seed in enumerate(run.SEEDS):
        for pos, case in enumerate([a, b]):
            text = task.encode(task.solve(case["rows"], case)) if pos == index % 2 else "{}"
            records["base", case["id"], seed] = {"text": text, "finish": "stop", "transport_retries": 0}
    result, _ = report._summary("base", {a["pair"]: [a, b]}, records)
    assert result["solve"] == 3 and result["complete"] == 0
    assert result["schema_errors"] == 3 and result["parse_errors"] == 0


def test_stratified_resampling_preserves_family_sizes():
    pairs = {i: ({"family": family, "rows": []},) * 2 for i, family in enumerate(["mu", "mu", "erp"])}
    scores = defaultdict(dict)
    for i in pairs:
        for arm in ("base", "direct", "ablation"):
            n = 3 if arm == "direct" and i == 2 else 0
            scores[arm][i] = {"complete": n, "solve": 2 * n, "plan": 2 * n, "both_plans": n, "pairs": 3, "requests": 6}
    effects = report._comparisons(pairs, scores)
    assert effects["direct_minus_ablation"]["complete"]["ci95"] == pytest.approx([1 / 3] * 2)


def test_invalid_outputs_do_not_count_as_refusal_or_numeric_answer():
    items = holdout.cases(672041)
    eligible = next(c for c in items if c["answer"]["difference"] is not None)
    failing = next(c for c in items if c["answer"]["failed"])
    numeric = task.encode(task.solve(eligible["rows"], eligible))
    refusal = task.encode(task.solve(failing["rows"], failing))
    assert report._grade(failing, numeric)["missed_failures"]
    assert report._grade(eligible, refusal)["refusals_eligible"]
    for text in (None, "{}", '{"difference":2,"decision":"insufficient"}'):
        miss = report._grade(failing, text)
        decline = report._grade(eligible, text)
        assert miss["invalid_failing"] and not miss["missed_failures"]
        assert decline["invalid_eligible"] and not decline["refusals_eligible"]


def test_plan_strata():
    a = {"answer": {"contrast": ["a", "b"], "minimum_count": 10}}
    assert report._stratum(a, a) == "equivalent"
    assert report._stratum(a, {"answer": dict(a["answer"], contrast=["b", "a"])}) == "reversal"
    assert report._stratum(a, {"answer": dict(a["answer"], minimum_count=20)}) == "minimum"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
