"""Check the scripted epoch corpus and non-SQL answers without executing any generated query."""

from collections import Counter

import pytest

from projects.eeg.lab import epoch_tasks as epoch

SPEC = {
    "metric": "erp",
    "summary": "mean",
    "first": "a",
    "second": "b",
    "limit": 5,
    "minimum": 2,
    "channel": "V1",
}


def test_epoch_training_never_contains_the_held_out_composition():
    records = list(epoch.examples())
    assert records == list(epoch.examples())
    assert Counter(split for split, _, _ in records) == {"train": 1024, "test": 64}
    labels = {"train": set(), "test": set()}
    queries = set()
    prompts = set()
    for split, spec, chat in records:
        assert set(spec) == set(SPEC)
        assert (spec["metric"], spec["summary"]) in {("erp", "mean"), ("erp", "peak"), ("power", "mean")}
        assert [m["role"] for m in chat] == ["user", "assistant"]
        labels[split].update([spec["first"], spec["second"]])
        prompts.add(chat[0]["content"])
        target = chat[1]["content"]
        assert target == epoch.gold(spec)
        assert ("100.0 *" in target) == (spec["metric"] == "power")
        assert ("MAX(a)" in target) == (spec["summary"] == "peak")
        queries.add(target)
    assert labels["train"].isdisjoint(labels["test"])
    assert len(queries) == len(prompts) == len(records)


def test_prompt_never_reveals_reference_fields():
    other = SPEC | {
        "channel": "V3",
        "first": "CC",
        "second": "DD",
        "limit": 42,
        "minimum": 7,
        "metric": "power",
        "summary": "peak",
    }
    question = "Use the requested analysis."
    assert epoch.prompt(other, question) == epoch.prompt(SPEC, question)
    assert epoch.prompt(SPEC, question).endswith(question)


@pytest.mark.parametrize(
    ("metric", "summary", "expected"),
    [("erp", "mean", 4.5), ("erp", "peak", 4), ("power", "mean", 92.5), ("power", "peak", 85)],
)
def test_epoch_mathematics(metric, summary, expected):
    spec = SPEC | {"metric": metric, "summary": summary}
    table = [
        ("A", "a", "V1", 1, 2, 3, 5),  # +1, +50%
        ("A", "a", "V1", 2, 4, 7, 3),  # +3, +75%
        ("A", "b", "V1", 1, 10, 9, 5),  # -1, -10%
        ("A", "b", "V1", 2, 8, 4, 4),  # -4, -50%
        ("A", "b", "V1", 3, 10, 888, 6),
        ("A", "a", "V2", 1, 1, 999, 1),
        ("B", "b", "V2", 1, 1, 999, 1),
        ("C", "a", "V1", 1, 1, 999, 8),
    ]
    assert epoch.reference(spec, table) == {"A": expected, "B": None, "C": None}
    reverse = spec | {"first": "b", "second": "a"}
    assert epoch.reference(reverse, table)["A"] == -expected
    assert epoch.reference(spec | {"minimum": 3}, table)["A"] is None
    assert epoch.reference(spec | {"limit": 4}, table)["A"] is None


def test_epoch_tables_are_deterministic_with_boundary_and_missing_probes():
    channels = ["V2", "V1", "P7"]
    first = epoch.rows(SPEC, 241, channels=channels)
    assert first == epoch.rows(SPEC, 241, channels=channels)
    assert first != epoch.rows(SPEC, 242, channels=channels)
    assert len({r[:4] for r in first}) == len(first)
    assert {r[2] for r in first} == set(channels)
    assert {r[1] for r in first} == {"a", "b"}
    assert all(r[4] > 0 for r in first)
    assert {5, 6} <= {r[-1] for r in first}
    result = epoch.reference(SPEC, first)
    assert len(result) == 8
    assert sum(v is None for v in result.values()) == 5
    assert epoch.reference(SPEC, first[::-1]) == result


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
