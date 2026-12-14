"""Check the fixed mention-order panel using scripted SQL only."""

import json
from collections import Counter
from itertools import product

import pytest

from projects.eeg.lab import epoch_tasks, paired_grade, paired_study, paired_tasks
from projects.eeg.lab import paired_language as panel


def test_crossed_phrasing_reports_and_stored_names():
    design = panel.design()
    assert len(design) == len({text for _, text, _ in design.values()}) == 256
    counts = Counter()
    for i in range(32):
        spec, _, family = design[f"{i}-0-0-0"]
        a, b = spec["first"], spec["second"]
        counts[spec["metric"], spec["summary"], spec["report"], family] += 1
        for order, extra in product(range(2), repeat=2):
            questions = []
            for d in range(2):
                current, prompt, phrasing = design[f"{i}-{order}-{extra}-{d}"]
                old, old_text = paired_study.design()[f"{i}-{spec['report']}-{d}-aligned"]
                assert current == old and phrasing == family
                question, labels = prompt.rsplit("\n\n", 1)[1].split("\nComplete list of stored condition names: ")
                assert question != old_text.rsplit("\n\n", 1)[1].splitlines()[0]
                assert question.count(a) == question.count(b) == 1 and question.index(a) < question.index(b)
                expected = [a, panel._decoy(i), b] if extra else [a, b]
                assert json.loads(labels) == (expected[::-1] if order else expected)
                questions.append(question)
            assert questions[0] != questions[1]
    for metric, summary in product(("erp", "power"), ("mean", "peak")):
        for family in range(4):
            assert counts[metric, summary, "person", family] == 1
        for report in paired_tasks.REPORTS:
            assert sum(counts[metric, summary, report, f] for f in range(4)) == 1
    for report, family in product(paired_tasks.REPORTS, range(4)):
        assert sum(n for (_, _, r, f), n in counts.items() if (r, f) == (report, family)) == 1


def test_oracle_and_opposite_for_every_request():
    for name, (spec, _, _) in panel.design().items():
        i, order, extra, direction = map(int, name.split("-"))
        data = panel.tables(i, extra)
        assert len(data) == 4
        if extra:
            for rows, original in zip(data, paired_study.tables(i), strict=True):
                assert {r[1] for r in rows} == {spec["first"], spec["second"], panel._decoy(i)}
                assert epoch_tasks.reference(spec, rows) == epoch_tasks.reference(spec, original)
            decoy = paired_tasks.gold(spec | {"first": panel._decoy(i)})
            assert not all(paired_grade.correct(decoy, spec, rows) for rows in data)
        assert all(paired_grade.correct(paired_tasks.gold(spec), spec, rows) for rows in data)
        assert not all(
            paired_grade.correct(paired_tasks.gold(paired_tasks.opposite(spec)), spec, rows) for rows in data
        )


def test_generation_and_order_only_ceiling(tmp_path, monkeypatch):
    lock = tmp_path / "lock.json"
    monkeypatch.setattr(panel, "LOCK", lock)
    lock.write_text(json.dumps(panel.freeze()))
    answers = tmp_path / "scripted.jsonl"
    (tmp_path / "checkpoint.json").write_text(json.dumps({"adapter": {"adapter_model.safetensors": "receipt"}}))

    def scripted(adapter, path, *, requests, retrained_sha256):
        assert adapter == tmp_path / "adapter" and retrained_sha256 == "receipt"
        assert len(requests) == 256
        with path.open("w") as stream:
            for key, body in requests:
                assert key["repetition"] == 1 and body["seed"] == 1042
                i = key["id"].split("-")[0]
                sql = paired_tasks.gold(panel.design()[f"{i}-0-0-0"][0])
                stream.write(json.dumps(key | {"text": sql, "finish": "stop"}) + "\n")

    monkeypatch.setattr(panel.confirm, "generate", scripted)
    panel.generate(tmp_path, answers)
    result = panel.score(answers)
    counts = result["arms"]["varied"]["all"]
    assert counts["ok"] == counts["reverse"] == 128
    assert counts["blocks"] == 32 and counts["pairs"] == 128
    assert all(counts[k] == v for k, v in result["order_only_ceiling"].items())
    answers.write_text("")
    with pytest.raises(ValueError):
        panel.score(answers)
    lock.write_text("{}")
    with pytest.raises(ValueError, match="panel changed"):
        panel.locked()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
