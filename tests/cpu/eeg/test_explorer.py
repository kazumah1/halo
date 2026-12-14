import json

import pytest

from projects.eeg.halo.explorer import build, transcript
from projects.eeg.halo.release_eval import EVIDENCE


def test_explorer_rejects_other_cohorts_before_reading_trajectories(tmp_path):
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    (trusted / "development.jsonl").write_bytes(b"another dataset")
    with pytest.raises(ValueError, match="designated synthetic"):
        build(tmp_path, tmp_path / "pairs.json", tmp_path / "archives", {})


def test_exchange_omits_internal_fields_and_preserves_reminder_status():
    row = {
        "success": True,
        "info": {"eeg_submission_nudged": True, "eeg_grade_reason": "accepted", "extra": "private"},
        "messages": [
            {"role": "system", "content": "private"},
            {"role": "user", "content": "prompt"},
            {
                "role": "assistant",
                "tool_calls": [{"id": "private", "function": {"name": "compute_spectrum", "arguments": '{"x":1}'}}],
            },
            {"role": "tool", "name": "compute_spectrum", "content": '{"ok":true}', "metadata": "private"},
            {"role": "assistant", "content": "partial JSON {"},
        ],
    }
    result = transcript(row, "A", 1043, "trained", "goal")
    assert "private" not in json.dumps(result)
    assert result["success"] and not result["success_without_reminder"]
    assert result["arm"] == "adapter" and result["seed"] == 1043
    assert result["turns"][1]["tool_calls"][0]["arguments"] == {"x": 1}
    assert result["turns"][2]["content"] == {"ok": True}
    assert result["turns"][3]["content"] == "partial JSON {"


def test_published_viewer_matches_every_arm_and_replication():
    template = (EVIDENCE.parent / "explorer.template.html").read_text()
    prefix, suffix = template.split("__RECORDINGS__")
    page = (EVIDENCE.parent / "pair-explorer.html").read_text()
    assert page.startswith(prefix) and page.endswith(suffix)
    data = json.loads(page.removeprefix(prefix).removesuffix(suffix))
    report = json.loads((EVIDENCE / "fixed-report.json").read_bytes())
    assert [pair["relation"] for pair in data] == ["invariant"] * 8 + ["reversed"] * 8 + ["count_threshold"] * 8
    assert all(len(pair["tasks"]) == 2 for pair in data)
    assert all(len(task["runs"]) == 9 for pair in data for task in pair["tasks"])

    for offset, arm in enumerate(("base", "trained", "checklist")):
        reference = report["comparison"]["arms"][arm]
        assert reference["sampling_seeds"] == [1042, 1043, 1044]
        counts = report["clients"]["counts"][arm]
        for key, metric in (
            ("native", "native"),
            ("direct", "native_direct"),
            ("client", "context_direct"),
            ("fallback", "context_fallback"),
        ):
            outcomes = [[task["runs"][i][key] for task in pair["tasks"]] for pair in data for i in range(offset, 9, 3)]
            assert sum(map(all, outcomes)) == counts["pairs"][metric]
            assert sum(map(sum, outcomes)) == counts["episodes"][metric]
        for i, rep in zip(range(offset, 9, 3), reference["pairs"], strict=True):
            for key, metric in (
                ("native", "success"),
                ("direct", "success_without_nudge"),
                ("decision", "correct_decision_reached"),
            ):
                assert sum(all(t["runs"][i][key] for t in pair["tasks"]) for pair in data) == rep[metric]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
