"""Native comparison tests. The optional integration fixture uses only archived Qwen responses."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from projects.eeg.contracts.spectral_tools import EVAL_TURN_TOKEN_LIMIT
from projects.eeg.evaluation.checklist import CHECKLIST_META_KEY, checklist_provenance, locked_checklist_prompt
from projects.eeg.halo.smoke_inputs import build_evaluation_config
from projects.eeg.lab import native_compare as nc


def _fixture(tmp_path):
    prompt = locked_checklist_prompt("v4")
    config = build_evaluation_config(Path("/pilot/public"), contract_version="v4")
    rollout = {
        "temperature": config["rollout_temperature"],
        "backend": "vllm",
        "max_tokens": EVAL_TURN_TOKEN_LIMIT,
        "max_episode_tokens": config["rollout_max_episode_tokens"],
        "request_timeout": 120,
    }
    common = {
        "type": "meta",
        "env_type": config["environment_type"],
        "max_turns": config["max_turns"],
        "num_samples": 1,
        "system_prompt": prompt,
        CHECKLIST_META_KEY: checklist_provenance(),
        "rollout": rollout,
    }
    header = common | {"model": nc.MODEL, "rollout": rollout | {"model_name": nc.MODEL, "request_timeout": 195}}
    data = b'{"task_id":"a","prompt":"Compare alpha"}\n'
    freeze = {
        "contract_version": "v4",
        "dataset_sha256": nc.report.digest(data),
        "cases": 1,
        "inputs": [{"task_id": "a"}],
    }
    trajectory = {
        "info": {
            "eeg_contract_version": "v4",
            "eeg_solved": False,
            "eeg_grade_reason": "missing_submission_or_evidence",
        },
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": "Compare alpha\nRecording handle: R"},
        ],
    }
    verdict = {"success": False, "reward": 0.0, "generation_error": None}
    results = [{"id": "a", "samples": [verdict | {"trajectory": trajectory}]}]
    row = {"type": "episode", "index": 0, "sample_index": 0, "id": "a"} | verdict | trajectory
    (tmp_path / "checklist-results.json").write_text(json.dumps(results))
    path = tmp_path / "checklist-trajectories.jsonl"
    path.write_text(json.dumps(header) + "\n" + json.dumps(row) + "\n")
    return (tmp_path, common, {}, freeze, data), header, row


def test_require_native_pair_and_requested_settings(tmp_path):
    args, header, row = _fixture(tmp_path)
    rows, digests = nc._hosted(*args)
    assert rows == [row] and len(digests) == 2
    for modified in (
        header | {"model": "other"},
        header | {"eeg_sampling_seed": 1042},
        header | {"eeg_serving_checkpoint": {}},
        header | {"rollout": header["rollout"] | {"model_name": "other"}},
    ):
        (tmp_path / "checklist-trajectories.jsonl").write_text(json.dumps(modified) + "\n" + json.dumps(row))
        with pytest.raises(ValueError, match="hosted metadata"):
            nc._hosted(*args)


def test_replay_checks_question_and_saved_verdict(tmp_path, monkeypatch):
    _, _, row = _fixture(tmp_path)
    grade = SimpleNamespace(success=False, reason="missing_submission_or_evidence", reward=0.0)
    episode = SimpleNamespace(case=SimpleNamespace(goal="Compare alpha", recording_handle="R"), grade=lambda _: grade)
    monkeypatch.setattr(nc.text_recovery, "replay_prefix", lambda *_: (episode, {}))
    assert not nc._native(tmp_path, row, None)
    with pytest.raises(ValueError, match="verdict"):
        nc._native(tmp_path, row | {"success": True}, None)
    row["messages"][1]["content"] += " with hints"
    with pytest.raises(ValueError, match="question"):
        nc._native(tmp_path, row, None)


@pytest.mark.skipif(not os.getenv("EEG_NATIVE_KIT"), reason="Requires the archived synthetic kit and pinned evaluator")
def test_full_archive_fixture(tmp_path):
    kit = Path(os.environ["EEG_NATIVE_KIT"])
    source = kit / "archives/synthetic/1042/base"
    # Stand-in for transport, using a copy of the trusted local base trajectories and no hosted inference.
    text = (source / "checklist-trajectories.jsonl").read_text()
    header, rows = text.split("\n", 1)
    meta = json.loads(header)
    del meta["eeg_sampling_seed"], meta["eeg_serving_checkpoint"]
    meta["model"] = meta["rollout"]["model_name"] = nc.MODEL
    meta["rollout"]["request_timeout"] = 195
    (tmp_path / "checklist-trajectories.jsonl").write_text(json.dumps(meta) + "\n" + rows)
    (tmp_path / "checklist-results.json").write_bytes((source / "checklist-results.json").read_bytes())
    result = nc.compare(kit, tmp_path)
    assert json.loads(json.dumps(result, sort_keys=True, allow_nan=False)) == result
    assert result["results"][nc.MODEL]["episodes"] == result["results"]["base"]["episodes"]
    assert all(item["tied"] == 24 for item in result["matched_pairs"]["base"].values())
    assert [result["results"][k]["episodes"]["native"] for k in ("base", "original", "candidate")] == [14, 43, 47]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
