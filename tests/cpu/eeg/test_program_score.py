"""Exercise program scoring with handwritten SQL and artificial measurements only."""

import json
from collections import Counter
from itertools import product

import pytest

from projects.eeg.lab import program_holdout, program_score

INVALID = "no query"
INSUFFICIENT = "SELECT DISTINCT subject, NULL, 'insufficient' FROM eeg"


def _query(case):
    sites = ", ".join(f"'{site}'" for site in case["selected"])
    return f"""WITH per_person AS (
        SELECT subject, MIN(n) AS nmin,
        ROUND(SUM(CASE WHEN condition='{case["first"]}' THEN value ELSE -value END) / {len(case["selected"])}, 4) AS d
        FROM eeg WHERE site IN ({sites}) AND feature='{case["feature"]}' GROUP BY subject)
        SELECT subject, CASE WHEN nmin >= {case["minimum"]} THEN d END,
        CASE WHEN nmin < {case["minimum"]} THEN 'insufficient'
        WHEN d > {case["margin"]} THEN 'higher' WHEN d < -{case["margin"]} THEN 'lower' ELSE 'within' END
        FROM per_person"""


@pytest.fixture(scope="module")
def fixture():
    synthetic = list(program_holdout.cases())
    external = []
    for panel in ("visual", "auditory", "motor"):
        for i, case in enumerate(synthetic[: 2 * program_score.PANELS[panel]]):
            rows = [
                ["X", c, s, f, 0, None] for c, s, f in product(case["conditions"], case["sites"], case["features"])
            ]
            pair = f"external-{panel}-{i // 2}"
            external.append(case | {"pair": pair, "id": f"{pair}-{i % 2}", "rows": rows})
    records = []
    for case in synthetic + external:
        good = _query(case)
        for arm in (*program_score.LOCAL, "api"):
            if arm == "api" and "rows" in case:
                continue
            for rep in range(1, 2 if arm == "api" else 4):
                text = INVALID
                if arm == "program":
                    text = {1: good, 2: f"```sql\n{good}\n```", 3: None}[rep]
                elif arm == "base" and case["id"].endswith("-0"):
                    text = good
                elif arm == "base_demo" and "rows" in case:
                    text = INSUFFICIENT
                elif arm == "program_demo" and "rows" in case:
                    text = good + " WHERE subject != 'X'"
                records.append(
                    {
                        "arm": arm,
                        "repetition": rep,
                        "id": case["id"],
                        "text": text,
                        "finish": "length" if text is None else "stop",
                    }
                )
    return synthetic + external, records


def test_matched_pairs_repetitions_and_components(fixture, monkeypatch):
    called = Counter()
    grade = program_score._grade

    def tracked(case, sql):
        called[case["id"], sql] += 1
        return grade(case, sql)

    monkeypatch.setattr(program_score, "_grade", tracked)
    result = program_score.summarize(*fixture)
    assert max(called.values()) == 1
    assert json.loads(json.dumps(result, sort_keys=True, allow_nan=False)) == result
    strict = result["strict"]["synthetic"]
    arms = strict["arms"]
    assert arms["program"]["solve"] == 96 and arms["program"]["complete"] == 48
    assert arms["program"]["truncated"] == 96 and arms["program"]["pairs"] == 144
    assert arms["base"]["solve"] == 144 and arms["base"]["complete"] == 0
    assert arms["api"]["requests"] == 96 and arms["api"]["pairs"] == 48
    assert arms["program"]["by_repetition"]["1"]["qc"] == 96
    assert all(counts["complete"] == 12 for counts in arms["program"]["by_edit"].values())
    for name in ("program_minus_base", "program_minus_base_demo"):
        contrast = strict["comparisons"][name]["complete"]
        assert contrast["delta"] == pytest.approx(1 / 3) and contrast["ci95"] == pytest.approx([1 / 3, 1 / 3])
        assert contrast["gained"] == 48 and contrast["lost"] == contrast["tied"] == 0
        assert contrast["by_edit"]["count"]["gained"] == 12
    fence = result["fence"]["synthetic"]["arms"]["program"]
    assert fence["unwrapped"] == 96 and fence["complete"] == 96
    for name, n in (("visual", 72), ("auditory", 72), ("motor", 36)):
        panel = result["strict"][name]
        assert "comparisons" not in panel and "api" not in panel["arms"]
        observed = panel["arms"]["base_demo"]
        assert observed["real_complete"] == n and observed["counterfactual_complete"] == observed["complete"] == 0
        probes = panel["arms"]["program_demo"]
        assert probes["counterfactual_complete"] == n and probes["real_complete"] == probes["complete"] == 0
        assert panel["arms"]["program"]["complete"] == n // 3


def test_reject_coverage_before_execution(fixture, monkeypatch):
    cases, rows = fixture
    monkeypatch.setattr(program_score, "_grade", lambda *args: pytest.fail("incomplete archive reached grading"))
    for broken in [
        rows[:-1],
        rows + [rows[0]],
        [rows[0] | {"repetition": True}, *rows[1:]],
        [row for row in rows if row["arm"] != "program_demo"],
        rows + [rows[-1] | {"arm": "api", "repetition": 1}],
        [row | {"repetition": 2} if row["arm"] == "api" else row for row in rows],
    ]:
        with pytest.raises(ValueError):
            program_score.summarize(cases, broken)
    with pytest.raises(ValueError):
        program_score.summarize(cases[:-2], rows)


@pytest.mark.parametrize("lang", ["sql", "SQL", "SQLite", ""])
def test_single_complete_block_only(lang):
    raw = f"\n```{lang}\r\n{INSUFFICIENT}\r\n```\n"
    assert program_score._strip(raw) == INSUFFICIENT
    for bad in ("Result:" + raw, raw + "trailing", raw + raw, "```python\nSELECT 1\n```", None):
        assert program_score._strip(bad) == bad


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
