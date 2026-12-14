"""Audit the frozen varied corpus, then optionally fit one language-only Ministral adapter with stock Halo."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from hashlib import file_digest, sha256
from pathlib import Path

import torch
import yaml
from datasets import Dataset, DatasetDict
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_chat_row_processor
from halo.data.turn_markers import resolve_eos_token_ids
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from projects.eeg.lab import program_varied, task

ROOT = Path(__file__).resolve().parents[3]
RECIPE = ROOT / "examples/sft/ministral3/ministral-3b-eeg.yaml"
LOCK = ROOT / "agent-docs/eeg/transfer-study/varied-lock.json"
STAGE = Path("/scratch/ministral")
OUTPUT = Path("/checkpoints/seed-42")
TOKENIZER = "a6c9602303db62839ffe4a29c203ce95dce625d72189b9d26099bc985ac06b72"


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _write(path, data):
    with path.open("x") as stream:
        stream.write(json.dumps(data, indent=2, sort_keys=True) + "\n")


def _rows():
    examples = list(program_varied.examples())
    if task.fingerprint(examples) != json.loads(LOCK.read_bytes())["training"]:
        raise ValueError("Training data differ from the frozen varied study")
    return conversations(examples)


def conversations(examples, *, train_rows=1024):
    data = {"train": [], "test": []}
    for split, _, chat in examples:
        data["train" if split == "train" else "test"].append({"messages": task.encode(chat), "tools": "[]"})
    if len(data["train"]) != train_rows or len(data["test"]) != 64:
        raise ValueError("Unexpected split sizes")
    return data


def _check_labels(ids, labels, expected):
    if (
        not expected
        or ids[-len(expected) :] != expected
        or labels != [LABEL_IGNORE_INDEX] * (len(ids) - len(expected)) + expected
    ):
        raise ValueError("Expected only the assistant marker, full SQL and EOS as labels")


def prepare(folder, config, *, conversations_by_split=None, recipe=RECIPE):
    files = {p.name: _digest(p) for p in sorted(folder.iterdir()) if p.is_file()}
    if task.fingerprint(files) != TOKENIZER:
        raise ValueError("Expected exactly the seven pinned Ministral tokenizer and configuration files")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    tokenizer.padding_side = "right"
    eos = resolve_eos_token_ids(
        tokenizer,
        AutoConfig.from_pretrained(folder, local_files_only=True),
        GenerationConfig.from_pretrained(folder, local_files_only=True),
    )
    marker = config["assistant_message_template"]
    process = build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=config["max_length"],
        conversation_field=config["conversation_field"],
        tools_field=config["tools_field"],
        eos_token_ids=eos,
    )
    collator = DataCollatorForCompletionOnlyLM(marker, tokenizer=tokenizer, eos_token_ids=eos)
    data = _rows() if conversations_by_split is None else conversations_by_split
    STAGE.mkdir(parents=True)
    dataset = config["dataset"][0]
    DatasetDict({k: Dataset.from_list(v) for k, v in data.items()}).save_to_disk(dataset)
    loaded = DatasetDict.load_from_disk(dataset)
    report = {"recipe_sha256": _digest(recipe), "tokenizer": files, "splits": {}}
    for split, rows in data.items():
        if loaded[split].to_list() != rows:
            raise ValueError("Saved conversations differ from the frozen export")
        digest = sha256()
        count = 0
        for row in rows:
            item = process(row)
            if not is_valid_example(item):
                raise ValueError("Halo rejected a conversation")
            labels = collator([item])["labels"][0].tolist()
            answer = json.loads(row["messages"])[-1]["content"]
            expected = tokenizer.encode(marker + answer + tokenizer.eos_token, add_special_tokens=False)
            _check_labels(item["input_ids"], labels, expected)
            count += len(expected)
            digest.update(task.encode([item["input_ids"], labels]).encode() + b"\n")
        report["splits"][split] = {
            "rows": len(rows),
            "assistant_tokens": count,
            "tokenized_sha256": digest.hexdigest(),
            "messages_sha256": task.fingerprint(rows),
        }
    _write(STAGE / "preflight.json", report)
    return _digest(STAGE / "preflight.json")


def _check_adapter(checkpoint, config):
    adapter = json.loads((checkpoint / "adapter_config.json").read_bytes())
    if (
        adapter["peft_type"] != "LORA"
        or adapter["base_model_name_or_path"] != config["model_name_or_path"]
        or adapter.get("revision") not in (None, config["model_revision"])
        or adapter["r"] != config["lora_r"]
        or adapter["lora_alpha"] != config["lora_alpha"]
    ):
        raise ValueError("Unexpected adapter config")
    with safe_open(checkpoint / "adapter_model.safetensors", framework="np") as weights:
        names = set()
        for key in sorted(weights.keys()):
            name, kind, suffix = key.rsplit(".", 2)
            if (
                not re.fullmatch(config["lora_target_modules"], name)
                or suffix != "weight"
                or kind not in ("lora_A", "lora_B")
            ):
                raise ValueError("Unexpected adapter tensor")
            shape = weights.get_slice(key).get_shape()
            if len(shape) != 2 or shape[int(kind == "lora_B")] != config["lora_r"]:
                raise ValueError("Unexpected adapter rank")
            names.add((name.split("language_model.")[-1], kind))
        if len(names) != 26 * 7 * 2 or {int(name.split(".")[1]) for name, _ in names} != set(range(26)):
            raise ValueError("Incomplete language adapter")


def fit(config, digest, *, recipe=RECIPE, output=OUTPUT):
    steps = config["max_steps"]
    if torch.cuda.device_count() != 1 or "H200" not in torch.cuda.get_device_name(0):
        raise ValueError("This experiment requires one H200")
    output.mkdir()
    state = output / "state"
    state.mkdir()
    shutil.copyfile(recipe, state / "training.yaml")
    shutil.copyfile(STAGE / "preflight.json", state / "preflight.json")
    command = [sys.executable, "-u", "-m", "scripts.training.sft", str(recipe)]
    with (output / "train.log").open("x") as log:
        subprocess.run(
            command,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=os.environ | {"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"},
        )
    checkpoint = Path(config["output_dir"]) / f"checkpoint-{steps}"
    trainer = checkpoint / "trainer_state.json"
    if json.loads(trainer.read_bytes())["global_step"] != steps:
        raise ValueError("Expected the final checkpoint")
    _check_adapter(checkpoint, config)
    shutil.copyfile(trainer, state / trainer.name)
    serving = output / "serving"
    (serving / "adapter").mkdir(parents=True)
    files = {}
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        files[name] = _digest(checkpoint / name)
        shutil.copyfile(checkpoint / name, serving / "adapter" / name)
        if _digest(serving / "adapter" / name) != files[name]:
            raise ValueError("Adapter copy mismatch")
    receipt = {
        "step": steps,
        "seed": config["seed"],
        "base_model": config["model_name_or_path"],
        "model_revision": config["model_revision"],
        "training_config_sha256": _digest(recipe),
        "preflight_sha256": digest,
        "trainer_state_sha256": _digest(trainer),
        "adapter": files,
    }
    _write(serving / "checkpoint.json", receipt)
    _write(output / "complete.json", {"step": steps, "receipt_sha256": _digest(serving / "checkpoint.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare-only", action="store_true")
    modes.add_argument("--preflight-sha256")
    args = parser.parse_args()
    recipe = yaml.safe_load(RECIPE.read_bytes())
    sha = prepare(args.tokenizer, recipe)
    sys.stdout.write(sha + "\n")
    sys.stdout.flush()
    if not args.prepare_only:
        if sha != args.preflight_sha256:
            raise ValueError("Preflight differs from the CPU audit")
        fit(recipe, sha)
