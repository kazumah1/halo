"""Audit plain assistant completions with the same Halo recipe used for the tool study."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from datasets import Dataset, DatasetDict
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_chat_row_processor
from halo.data.turn_markers import resolve_eos_token_ids
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from projects.eeg.halo.sft_preflight import RECIPE, load_training_dataset, training_split_sha256
from projects.eeg.lab import ablation, program_grade, program_train, program_varied, synthesis
from projects.eeg.lab.task import CHECK, SYSTEM, encode, fingerprint, grade


def bake(root, tokenizer_dir, output, control=False, program=False, varied=False):
    examples = ablation.examples if control else synthesis.examples
    contract = [SYSTEM, CHECK]
    evaluate = grade
    if program or varied:
        contract = [program_train.SYSTEM]
        examples = program_varied.examples if varied else program_train.examples
        evaluate = program_grade.grade
    if output.exists():
        raise FileExistsError(output)
    config = yaml.safe_load(RECIPE.read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    tokenizer.padding_side = "right"
    eos = resolve_eos_token_ids(
        tokenizer,
        AutoConfig.from_pretrained(tokenizer_dir, local_files_only=True),
        GenerationConfig.from_pretrained(tokenizer_dir, local_files_only=True),
    )
    process = build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=config["max_length"],
        conversation_field=config["conversation_field"],
        tools_field=config["tools_field"],
        eos_token_ids=eos,
    )
    collate = DataCollatorForCompletionOnlyLM(
        config["assistant_message_template"],
        tokenizer=tokenizer,
        eos_token_ids=eos,
        train_on_last_assistant_only=config["train_on_last_assistant_only"],
    )
    data = {"train": [], "test": []}
    for split, case, chat in examples():
        if not evaluate(case, chat[-1]["content"])["solve"]:
            raise ValueError("Invalid reference")
        data["train" if split == "train" else "test"].append({"messages": encode(chat), "tools": "[]"})
    report = {
        "contract_sha256": fingerprint(contract),
        "recipe_sha256": sha256(RECIPE.read_bytes()).hexdigest(),
        "splits": {},
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "dataset"
        DatasetDict({k: Dataset.from_list(rows) for k, rows in data.items()}).save_to_disk(path)
        loaded = load_training_dataset(path, config)
        for key, expected in data.items():
            source = root / ("train.jsonl" if key == "train" else "validation.jsonl")
            rows = [json.loads(line) for line in source.read_bytes().splitlines()]
            if (
                loaded[key].to_list() != expected
                or [{"messages": encode(row["messages"]), "tools": encode(row["tools"])} for row in rows] != expected
            ):
                raise ValueError("Training export or saved data mismatch")
            count = 0
            for row in loaded[key]:
                processed = process(row)
                if not is_valid_example(processed):
                    raise ValueError("Halo rejected example")
                labels = collate([processed])["labels"][0].tolist()
                kept = [t for t in labels if t != LABEL_IGNORE_INDEX]
                answer = json.loads(row["messages"])[-1]["content"]
                if tokenizer.decode(kept) != "<|im_start|>assistant\n" + answer + "<|im_end|>":
                    raise ValueError("Halo labels differ from the assistant turn")
                count += len(kept)
            report["splits"][key] = {
                "rows": len(expected),
                "assistant_tokens": count,
                "content_sha256": training_split_sha256(loaded[key]),
                "source_sha256": sha256(source.read_bytes()).hexdigest(),
            }
        (path / "eeg-preflight.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        path.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "tokenizer_dir", "output"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--control", action="store_true")
    mode.add_argument("--program", action="store_true")
    mode.add_argument("--varied", action="store_true")
    bake(**vars(parser.parse_args()))
