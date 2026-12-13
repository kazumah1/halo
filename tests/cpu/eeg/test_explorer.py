import json

import pytest

from projects.eeg.halo.explorer import build, transcript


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
