"""Check that native Halo pilot results and trajectory exports describe the same frozen run."""

import hashlib
import json
from pathlib import Path

from projects.eeg.contracts.erp_tools import EEG_SYSTEM_PROMPTS, EEGContractVersion
from projects.eeg.contracts.spectral_tools import EVAL_TURN_TOKEN_LIMIT
from projects.eeg.evaluation.checklist import CHECKLIST_META_KEY, checklist_provenance, locked_checklist_prompt
from projects.eeg.halo.smoke_inputs import build_evaluation_config


def _require_native_header(meta: dict, contract_version: EEGContractVersion) -> None:
    config = build_evaluation_config(Path("/pilot/public"), contract_version=contract_version)
    if meta.get("type") != "meta" or meta.get("env_type") != config["environment_type"]:
        raise ValueError("trajectories must come from the native Halo EEG evaluator")
    if meta.get("num_samples") != 1 or meta.get("max_turns") != config["max_turns"]:
        raise ValueError("native trajectory turn or sample cap differs from the pilot")
    rollout = meta.get("rollout") or {}
    expected = {
        "backend": "vllm",
        "max_tokens": EVAL_TURN_TOKEN_LIMIT,
        "max_episode_tokens": config["rollout_max_episode_tokens"],
        "temperature": config["rollout_temperature"],
    }
    if any(rollout.get(key) != value for key, value in expected.items()):
        raise ValueError("native trajectory rollout settings differ from the pilot")
    if not isinstance(meta.get("model"), str) or not meta["model"]:
        raise ValueError("native trajectory model alias is missing")


def _check_episode(
    task_id: str,
    index: int,
    prompt: str,
    result: dict,
    episode: dict,
    contract_version: EEGContractVersion,
    system_prompt: str,
) -> bool:
    if (episode.get("type"), episode.get("index"), episode.get("id"), episode.get("sample_index")) != (
        "episode",
        index,
        task_id,
        0,
    ):
        raise ValueError("native trajectory order differs from the frozen dataset")
    if type(episode.get("success")) is not type(result.get("success")) or any(
        episode.get(key) != result.get(key) for key in ("success", "reward", "generation_error", "stats")
    ):
        raise ValueError(f"native trajectory verdict differs from the base result for {task_id}")
    trajectory = result.get("trajectory")
    if trajectory is None:
        if "error" in result or "generation_error" in result:
            return False
        raise ValueError(f"native trajectory payload is missing for {task_id}")
    if any(episode.get(key) != value for key, value in trajectory.items()):
        raise ValueError(f"native trajectory payload differs from the base result for {task_id}")
    messages = trajectory.get("messages") or []
    if not messages or messages[0].get("role") != "system" or messages[0].get("content") != system_prompt:
        raise ValueError(f"native trajectory uses a different system prompt for {task_id}")
    user_turns = [message.get("content") for message in messages if message.get("role") == "user"]
    prefix = f"{prompt}\nRecording handle: "
    if not user_turns or not isinstance(user_turns[0], str) or not user_turns[0].startswith(prefix):
        raise ValueError(f"native trajectory does not open with the frozen goal for {task_id}")
    info = trajectory.get("info") or {}
    if "context" in info or any(key.startswith("_") for key in info):
        raise ValueError(f"native trajectory exposes private grading state for {task_id}")
    if info.get("eeg_contract_version", "v0") != contract_version:
        raise ValueError(f"native trajectory uses a different grading contract for {task_id}")
    return True


def verify_native_artifacts(
    freeze: dict, dataset: bytes, base: list[dict], trajectories: bytes, *, checklist_control: bool = False
) -> dict:
    """Verify reproducible inputs and paired native outputs; provider provenance is checked separately."""
    if hashlib.sha256(dataset).hexdigest() != freeze["dataset_sha256"]:
        raise ValueError("served dataset digest does not match the freeze")
    frozen_ids = [item["task_id"] for item in freeze["inputs"]]
    rows = [json.loads(line) for line in dataset.splitlines()]
    if (
        [row["task_id"] for row in rows] != frozen_ids
        or len(frozen_ids) != len(set(frozen_ids))
        or len(rows) != freeze["cases"]
    ):
        raise ValueError("served dataset task IDs differ from the freeze")
    if [row["id"] for row in base] != frozen_ids:
        raise ValueError("base result task IDs or order differ from the freeze")
    if not rows:
        raise ValueError("frozen dataset is empty")
    records = [json.loads(line) for line in trajectories.splitlines()]
    if len(records) != len(rows) + 1:
        raise ValueError("native trajectory episode count differs from the freeze")
    meta, *episodes = records
    contract_version = freeze.get("contract_version", "v0")
    if contract_version not in EEG_SYSTEM_PROMPTS:
        raise ValueError("unknown frozen EEG contract")
    _require_native_header(meta, contract_version)
    system_prompt = EEG_SYSTEM_PROMPTS[contract_version]
    if checklist_control:
        system_prompt = locked_checklist_prompt(contract_version)
        if meta.get(CHECKLIST_META_KEY) != checklist_provenance() or meta.get("system_prompt") != system_prompt:
            raise ValueError("native checklist header differs from the locked prompt")
    elif CHECKLIST_META_KEY in meta:
        raise ValueError("native trajectory unexpectedly uses the checklist control")
    count = 0
    for index, (row, base_row, episode) in enumerate(zip(rows, base, episodes, strict=True)):
        if len(base_row["samples"]) != 1:
            raise ValueError("base result has a different sample count")
        count += _check_episode(
            row["task_id"], index, row["prompt"], base_row["samples"][0], episode, contract_version, system_prompt
        )
    return {"model_alias": meta["model"], "episodes": len(episodes), "native_trajectories": count}
