"""Common envelope rules on scripted answers, using no inference or network."""

import json

import pytest

from projects.eeg.lab import envelope, frontier, holdout, panels, report, run, task

PLAN = {
    "protocol_id": "alpha_welch_v0",
    "roi_profile": "posterior4",
    "contrast": ["eyes_closed", "eyes_open"],
    "condition_map": {"A": "eyes_open", "B": "eyes_closed"},
    "minimum_count": 10,
    "apply_supplied_flags": True,
}
OBJ = task.encode(PLAN)
FENCED = f"```json\n{OBJ}\n```"


@pytest.mark.parametrize("wrapped", [FENCED, f" \n```\r\n{OBJ}\r\n```\t"])
def test_exact_fence(wrapped):
    assert envelope.unwrap(wrapped, "strict") == wrapped
    for mode in ("fence", "terminal"):
        assert envelope.unwrap(wrapped, mode) == OBJ


@pytest.mark.parametrize("suffix", [OBJ, FENCED])
def test_prose_before_answer(suffix):
    raw = "I divided 20 by 2. The order is fixed.\n" + suffix
    assert envelope.unwrap(raw, "fence") == raw
    assert envelope.unwrap(raw, "terminal") == OBJ


@pytest.mark.parametrize(
    "raw",
    [
        None,
        FENCED + " done",
        OBJ + " end",
        OBJ + " then " + OBJ,
        OBJ + "\n" + FENCED,
        FENCED + "\n" + FENCED,
        FENCED + OBJ,
        "Example {}\n" + OBJ,
        "Here: [" + OBJ,
        "[" + OBJ + "]",
        "Here is an incomplete object { " + OBJ,
        "```python\n" + OBJ + "\n```",
        "Here: " + OBJ[:-1],
        "Output: " + OBJ[:-1] + ',"minimum_count":10}',
        "```json\n" + OBJ + " " + OBJ + "\n```",
    ],
)
def test_ambiguous_or_invalid_envelopes(raw):
    for mode in envelope.MODES:
        assert envelope.unwrap(raw, mode) == raw


def test_schema_and_field_errors_are_distinct():
    case = {"answer": PLAN}
    schema = envelope._metrics(case, {"text": "Result: {}", "finish": None}, "terminal")
    assert schema["schema_errors"] == schema["unknown_finish"] == 1 and not schema["wrong_plan"]
    row = {"text": task.encode(PLAN | {"minimum_count": 20, "contrast": PLAN["contrast"][::-1]}), "finish": "stop"}
    wrong = envelope._metrics(case, row, "strict")
    assert wrong["wrong_plan"] == wrong["wrong_minimum"] == wrong["wrong_direction"] == 1
    table = holdout.cases(672041)[0]
    out = task.solve(table["rows"], table)
    out.update(sites=out["sites"][::-1], first="wrong", margin=out["margin"] + 1)
    metrics = envelope._metrics(table, {"text": task.encode(out), "finish": "length"}, "strict")
    assert metrics["wrong_first"] == metrics["wrong_margin"] == metrics["truncated"] == 1
    assert not metrics["wrong_sites"] and not metrics["schema_errors"]


def test_common_comparison(tmp_path, monkeypatch):
    items = {"unseen": holdout.cases(672041)}
    for name in ("synthetic", "blind"):
        items[name] = [
            {
                "pair": str(i // 2),
                "id": f"{name}{i}",
                "answer": PLAN,
                "messages": [{"role": "user", "content": f"Test {i}"}],
            }
            for i in range(48)
        ]
    fixed = {}
    answers = {}
    for name, cases in items.items():
        (tmp_path / f"{name}.jsonl").write_text("".join(task.encode(case) + "\n" for case in cases))
        fixed[name] = {"n": len(cases), "sha256": panels.digest(cases)}
        for case in cases:
            answers[case["id"]] = task.encode(task.solve(case["rows"], case)) if name == "unseen" else OBJ
    manifest = tmp_path / "panels.json"
    manifest.write_text(task.encode(fixed))
    monkeypatch.setattr(report, "MANIFEST", manifest)
    models = {"ablation": "eeg-sft-" + "d" * 64, **report.ALIASES}
    local = tmp_path / "local"
    rows = []
    for key, _ in run.tasks(tmp_path, list(items), models):
        text = answers[key["id"]]
        if key["arm"] == "base":
            text = f"```\n{text}\n```"
        rows.append(key | {"text": text, "transport_retries": 0, "finish": "stop", "usage": {}})
    header = {
        "models": models,
        "panels": list(items),
        "seeds": list(run.SEEDS),
        "sampling": run.SAMPLING,
        "n": len(rows),
    }
    local.write_text("".join(task.encode(r) + "\n" for r in [header, *rows]))
    hosted = []
    expected = [
        (name, case, prompt)
        for name, cases in items.items()
        for variant, case, prompt in panels.requests_for(name, cases)
        if variant in ("table", "plan")
    ]
    monkeypatch.setattr(frontier, "inputs", lambda root: iter(expected))
    for i, model in enumerate(frontier.MODELS):
        path = tmp_path / f"hosted-{i}"
        hosted.append(path)
        rows = [
            {
                "panel": name,
                "id": case["id"],
                "model": model,
                "request": task.fingerprint(frontier.payload(model, prompt)),
                "text": ("Answer: " if i == 0 or j % 2 else "") + answers[case["id"]],
                "finish": "length" if j == 0 else "stop",
            }
            for j, (name, case, prompt) in enumerate(expected)
        ]
        path.write_text("".join(task.encode(r) + "\n" for r in rows))
    result = envelope.score(tmp_path, [local], hosted)
    assert json.dumps(result, allow_nan=False)
    scores = result["panels"]["unseen"]
    assert scores["strict"]["direct_minus_base"]["complete"] == 1
    assert scores["fence"]["direct_minus_base"]["complete"] == 0
    assert scores["fence"]["arms"]["base"]["complete"] == 216
    for model, path in zip(frontier.MODELS, hosted, strict=True):
        assert scores["fence"]["arms"][model]["complete"] == 0
        assert scores["terminal"]["arms"][model]["complete"] == 72
        assert scores["terminal"]["arms"][model]["truncated"] == 1
        for panel, counts in frontier.score(tmp_path, path).items():
            strict = result["panels"][panel]["strict"]["arms"][model]
            assert all(strict[k] == v for k, v in counts.items())
    with pytest.raises(ValueError, match="Repeated"):
        envelope._hosted(hosted + hosted, items, {})
    rows[0]["request"] = "wrong"
    hosted[-1].write_text("".join(task.encode(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="Mismatched"):
        envelope._hosted([hosted[-1]], items, {})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
