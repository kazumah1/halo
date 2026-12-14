"""Exercise the one-response control without any EEG samples or model calls."""

import json
from hashlib import sha256

import pytest

from projects.eeg.lab.plan_control import SYSTEM, cases, grade


def _answer():
    return {
        "protocol_id": "alpha_welch_v0",
        "roi_profile": "occipital2",
        "condition_map": {"R": "eyes_open", "L": "eyes_closed"},
        "contrast": ["eyes_closed", "eyes_open"],
        "minimum_count": 10,
        "apply_supplied_flags": False,
    }


def _pilot(root):
    trusted = root / "trusted"
    trusted.mkdir()
    lines = []
    inputs = []
    for i in range(48):
        task = f"t-{i:024x}"
        public = root / "public" / task
        public.mkdir(parents=True)
        digest = f"{i // 2:064x}"
        plan = _answer()
        if i % 2:
            plan["minimum_count"] = 20
        goal = f"Use {plan['minimum_count'] * 2} clean seconds per condition."
        identity = {"task_id": task, "input_digest": digest}
        raw = json.dumps(
            {
                **identity,
                "family": "alpha_compare",
                "condition_map": plan["condition_map"],
                "goal": goal,
                "recording_handle": "private-marker",
            }
        ).encode()
        (public / "case.json").write_bytes(raw)
        inputs.append({"task_id": task, "case_sha256": sha256(raw).hexdigest(), "signal_sha256": digest})
        trusted_plan = json.dumps({**identity, "required_plan": plan})
        lines.append(json.dumps({"task_id": task, "prompt": goal, "verifier_spec": trusted_plan}))
    dataset = "\n".join(lines).encode()
    (trusted / "development.jsonl").write_bytes(dataset)
    (trusted / "freeze.json").write_text(
        json.dumps({"inputs": inputs, "dataset_sha256": sha256(dataset).hexdigest(), "contract_version": "v4"})
    )


def test_export_contains_only_public_goal_and_map(tmp_path):
    _pilot(tmp_path)
    panel = cases(tmp_path)
    assert len(panel) == 48
    assert len({row["pair"] for row in panel}) == 24
    assert panel[0]["pair"] == panel[1]["pair"]
    assert sha256(SYSTEM.encode()).hexdigest() == "8b039866529356e5ea802234e0665661ee8eb5d3067eb91165677625633cae9e"
    assert panel[0]["messages"] == [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": 'Event map: {"L": "eyes_closed", "R": "eyes_open"}\nRequest: Use 20 clean seconds per condition.',
        },
    ]
    assert all(grade(panel[0], json.dumps(_answer())).values())
    assert grade(panel[1], json.dumps(_answer()))["minimum"] is False
    assert all(grade(panel[1], json.dumps({**_answer(), "minimum_count": 20})).values())


def test_changed_question_or_answer_rejected(tmp_path):
    _pilot(tmp_path)
    public = next((tmp_path / "public").glob("*/case.json"))
    saved = public.read_bytes()
    public.write_bytes(saved + b" ")
    with pytest.raises(ValueError, match="Digest mismatch"):
        cases(tmp_path)
    public.write_bytes(saved)
    (tmp_path / "trusted" / "development.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="Digest mismatch"):
        cases(tmp_path)


def test_plan_misses_are_separate(subtests):
    case = {"answer": _answer()}
    for field, value, metric in [
        ("roi_profile", "posterior4", "roi"),
        ("contrast", ["eyes_open", "eyes_closed"], "direction"),
        ("apply_supplied_flags", True, "flags"),
        ("minimum_count", 20, "minimum"),
        ("condition_map", {"L": "eyes_open", "R": "eyes_closed"}, "mapping"),
    ]:
        with subtests.test(field):
            metrics = grade(case, json.dumps({**case["answer"], field: value}))
            assert {k for k, v in metrics.items() if not v} == {"solve", metric}


def test_no_type_coercion_or_json_repair(subtests):
    case = {"answer": _answer()}
    for change in [
        {"minimum_count": 10.0},
        {"minimum_count": 40},
        {"apply_supplied_flags": 0},
        {"extra": 1},
        {"contrast": None},
    ]:
        with subtests.test(change):
            metrics = grade(case, json.dumps({**case["answer"], **change}))
            assert metrics["parse"] and not metrics["schema"] and not metrics["solve"]
    raw = json.dumps(case["answer"])
    for text in ["", "[]", "null", "answer " + raw, '{"minimum_count":10,' + raw[1:], raw + raw]:
        with subtests.test(text):
            assert not any(grade(case, text).values())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
