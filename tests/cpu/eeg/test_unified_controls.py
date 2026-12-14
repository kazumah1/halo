"""Every control must ask the identical question and use the unmodified base."""

import json

import pytest

from projects.eeg.lab import ministral_confirm, unified_controls, unified_fit, unified_panel


def test_untuned_controls():
    assert unified_controls.freeze() == json.loads(unified_controls.LOCK.read_bytes())
    assert ministral_confirm.model.ARMS == ("base", "base_demo", "varied")
    rows = list(unified_fit.examples())
    prefix = [message for i in (0, 4, 12, 20, 28) for message in rows[i][2]]
    for arm in unified_controls.ARMS:
        jobs = unified_controls.requests(arm)
        for (key, body), (meta, raw) in zip(jobs, unified_panel.requests(), strict=True):
            assert key["arm"] == arm
            assert (key["id"], key["repetition"]) == (meta["id"], meta["repetition"])
            assert body == raw | {"messages": (prefix if arm == "base_demo" else []) + raw["messages"]}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
