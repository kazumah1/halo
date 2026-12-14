"""The retriever can see only complete training plans and a new public request."""

import json

import pytest

from projects.eeg.lab.retrieval import build_index, predict


def _record(task, goal, minimum):
    entry = {"task_id": task, "goal": goal, "input_digest": task + "-digest", "split": "train"}
    messages = [{"role": "tool", "name": "inspect_recording", "content": json.dumps(entry)}]
    if minimum is not None:
        plan = {
            "protocol_id": "alpha_welch_v0",
            "roi_profile": "posterior4",
            "apply_supplied_flags": True,
            "condition_map": {"x": "eyes_open", "y": "eyes_closed"},
            "minimum": minimum,
            "contrast": ["eyes_open", "eyes_closed"],
        }
        function = {"name": "commit_plan", "arguments": json.dumps({"plan": plan})}
        messages.append({"role": "assistant", "tool_calls": [{"function": function}]})
    return entry, messages


def _messages(text):
    return [
        {"role": "system", "content": "shared"},
        {"role": "user", "content": 'Event map: {"7":"eyes_closed","9":"eyes_open"}\nRequest: ' + text},
    ]


def test_bigrams_distinguish_reversals_and_first_neighbor_wins_ties():
    a, first = _record("a", "red green blue", {"unit": "seconds", "amount": 20})
    b, second = _record("b", "blue green red", {"unit": "windows", "amount": 20})
    bank = build_index([first, second], {"provenance": [a, b]})
    task, answer = predict(bank, _messages("BLUE green, red!"))
    assert task == "b"
    assert answer["minimum_count"] == 20
    assert answer["condition_map"] == {"7": "eyes_closed", "9": "eyes_open"}
    task, answer = predict(bank, _messages("green"))
    assert task == "a"
    assert answer["minimum_count"] == 10


def test_cosine_penalizes_extra_words():
    a, first = _record("a", "blue green red yellow yellow", {"unit": "windows", "amount": 20})
    b, second = _record("b", "blue green", {"unit": "seconds", "amount": 20})
    bank = build_index([first, second], {"provenance": [a, b]})
    assert predict(bank, _messages("blue green"))[0] == "b"


def test_unseen_or_abstained_rows_do_not_supply_plans():
    a, abstain = _record("a", "exact query", None)
    b, other = _record("b", "alternative plan", {"unit": "seconds", "amount": 40})
    c, unused = _record("c", "exact query", {"unit": "windows", "amount": 10})
    manifest = {"provenance": [a, b, c]}
    bank = build_index([abstain, other], manifest)
    task, answer = predict(bank, _messages("exact query"))
    assert task == "b" and answer["minimum_count"] == 20
    with pytest.raises(ValueError, match="No complete"):
        build_index([abstain], manifest)
    c["split"] = "validation"
    with pytest.raises(ValueError, match="missing"):
        build_index([unused], manifest)
    with pytest.raises(ValueError, match="duplicated"):
        build_index([other, other], manifest)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
