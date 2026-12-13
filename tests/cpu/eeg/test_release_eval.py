import argparse
import json
from pathlib import Path

import pytest

from projects.eeg.halo import release_eval


@pytest.mark.parametrize("value", ["owner/name", "owner/name@main", "../name@" + "0" * 40, "--help@" + "1" * 40])
def test_requires_pinned_hub_revision(value):
    with pytest.raises(argparse.ArgumentTypeError):
        release_eval.hub_revision(value)


def test_downloads_only_release_inputs(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(release_eval, "docker_run", lambda *args: calls.append(args))
    inputs = tmp_path / "inputs"
    release_eval.stage(inputs, ("owner/model", "a" * 40), ("owner/data", "b" * 40))
    assert len(calls) == 2
    assert "seed-*/serving/*" in calls[0] and "a" * 40 in calls[0]
    assert "cohort/*" in calls[1] and "isolation.json" in calls[1] and "b" * 40 in calls[1]
    assert all("HF_HUB_DISABLE_IMPLICIT_TOKEN=1" in call and "--token" not in call for call in calls)
    assert (inputs / "protocol.json").read_bytes() == (release_eval.EVIDENCE / "replay-protocol.json").read_bytes()
    with pytest.raises(FileExistsError):
        release_eval.stage(inputs, ("owner/model", "a" * 40), ("owner/data", "b" * 40))


@pytest.mark.parametrize(
    ("filename", "counts"),
    [("sealed-aggregate.json", (120, 128, 62, 128)), ("modal-replay/report.json", (119, 135, 58, 135))],
)
def test_reports_both_endpoints_for_each_arm(filename, counts):
    report = json.loads((Path("agent-docs/eeg/release/evidence") / filename).read_bytes())
    summary = release_eval.summarize(report)
    assert [(r["training_seed"], r["sampling_seed"]) for r in summary["paired_repetitions"]] == [
        (42, 1042),
        (43, 1043),
        (44, 1044),
    ]
    metrics = [
        summary["pooled"][arm][key] for key in ("success", "success_without_nudge") for arm in ("base", "trained")
    ]
    assert tuple(m["count"] for m in metrics) == counts
    assert all(m["of"] == 159 for m in metrics)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
