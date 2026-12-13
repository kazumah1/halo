import hashlib
import json

import pytest

from projects.eeg.contracts.spectral_tools import SYSTEM_PROMPTS
from projects.eeg.evaluation.checklist import CHECKLIST_META_KEY, checklist_provenance, locked_checklist_prompt
from projects.eeg.halo.native_artifacts import verify_native_artifacts


def _case():
    dataset = b'{"task_id":"a","prompt":"Compare alpha","verifier_spec":"{}"}\n'
    freeze = {"dataset_sha256": hashlib.sha256(dataset).hexdigest(), "cases": 1, "inputs": [{"task_id": "a"}]}
    trajectory = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPTS["v0"]},
            {"role": "user", "content": "Compare alpha\nRecording handle: rec-a"},
        ],
        "info": {"eeg_solved": True},
        "done": True,
        "truncated": False,
        "total_reward": 1.0,
        "reasoning_effort": None,
    }
    base = [{"id": "a", "samples": [{"success": True, "reward": 1.0, "trajectory": trajectory}]}]
    meta = {
        "type": "meta",
        "env_type": "eeg_spectral",
        "model": "eeg-policy",
        "max_turns": 10,
        "num_samples": 1,
        "rollout": {"max_tokens": 1024, "max_episode_tokens": 4096, "temperature": 0.2, "backend": "vllm"},
    }
    episode = {
        "type": "episode",
        "index": 0,
        "id": "a",
        "sample_index": 0,
        "success": True,
        "reward": 1.0,
        **json.loads(json.dumps(trajectory)),
    }
    return freeze, dataset, base, [meta, episode]


def _jsonl(rows):
    return ("\n".join(map(json.dumps, rows)) + "\n").encode()


def test_verification_matches_native_results_and_transcript():
    freeze, dataset, base, rows = _case()
    report = verify_native_artifacts(freeze, dataset, base, _jsonl(rows))
    assert report == {"model_alias": "eeg-policy", "episodes": 1, "native_trajectories": 1}


def test_v1_native_artifact_requires_matching_prompt_and_scoring_contract():
    freeze, dataset, base, rows = _case()
    for trajectory in (rows[1], base[0]["samples"][0]["trajectory"]):
        trajectory["messages"][0]["content"] = SYSTEM_PROMPTS["v1"]
        trajectory["info"]["eeg_contract_version"] = "v1"
    with pytest.raises(ValueError, match="different system prompt"):
        verify_native_artifacts(freeze, dataset, base, _jsonl(rows))
    freeze["contract_version"] = "v1"
    assert verify_native_artifacts(freeze, dataset, base, _jsonl(rows))["native_trajectories"] == 1
    for trajectory in (rows[1], base[0]["samples"][0]["trajectory"]):
        del trajectory["info"]["eeg_contract_version"]
    with pytest.raises(ValueError, match="different grading contract"):
        verify_native_artifacts(freeze, dataset, base, _jsonl(rows))


@pytest.mark.parametrize("mutation", [None, "header", "episode", "undeclared"])
def test_checklist_requires_explicit_selection_and_a_matching_locked_prompt(mutation):
    freeze, dataset, base, rows = _case()
    freeze["contract_version"] = "v4"
    prompt = locked_checklist_prompt("v4")
    rows[0].update({"system_prompt": prompt, CHECKLIST_META_KEY: checklist_provenance()})
    for trajectory in (rows[1], base[0]["samples"][0]["trajectory"]):
        trajectory["messages"][0]["content"] = prompt if mutation != "episode" else SYSTEM_PROMPTS["v4"]
        trajectory["info"]["eeg_contract_version"] = "v4"
    if mutation == "header":
        rows[0][CHECKLIST_META_KEY]["system_prompt_sha256"] = "unverified"
    if mutation:
        with pytest.raises(ValueError, match="checklist|system prompt"):
            verify_native_artifacts(freeze, dataset, base, _jsonl(rows), checklist_control=mutation != "undeclared")
    else:
        assert (
            verify_native_artifacts(freeze, dataset, base, _jsonl(rows), checklist_control=True)["native_trajectories"]
            == 1
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("dataset", "dataset digest"),
        ("standalone", "native"),
        ("budget", "rollout"),
        ("turn_budget", "rollout"),
        ("verdict", "verdict"),
        ("prompt", "frozen goal"),
        ("missing", "episode count"),
    ],
)
def test_rejects_nonmatching_served_artifact(mutation, message):
    freeze, dataset, base, rows = _case()
    if mutation == "dataset":
        dataset += b" "
    elif mutation == "standalone":
        rows[0]["env_type"] = "standalone"
    elif mutation == "budget":
        rows[0]["rollout"]["max_episode_tokens"] = 8192
    elif mutation == "turn_budget":
        rows[0]["rollout"]["max_tokens"] = 4096
    elif mutation == "verdict":
        rows[1]["success"] = False
    elif mutation == "prompt":
        row = rows[1]["messages"][1]
        row["content"] = "A different goal\nRecording handle: rec-a"
        base[0]["samples"][0]["trajectory"]["messages"][1].update(row)
    else:
        rows.pop()
    with pytest.raises(ValueError, match=message):
        verify_native_artifacts(freeze, dataset, base, _jsonl(rows))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
