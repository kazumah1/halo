"""Build and audit the Halo SFT dataset from a verified, training-only EEG export."""

import argparse
import json
import re
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from datasets import Dataset, DatasetDict
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_chat_row_processor
from halo.data.sources.loading import load_datasets_auto
from halo.data.turn_markers import resolve_eos_token_ids
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from projects.eeg.contracts.spectral_tools import SYSTEM_PROMPTS, SpectralContractVersion
from projects.eeg.data.demonstrations import EpisodeContract, contract_sha256
from projects.eeg.data.export_contract import build_contract

RECIPE = Path(__file__).resolve().parents[3] / "examples/sft/qwen3/qwen3-4b-eeg-lora.yaml"


def training_split_sha256(rows) -> str:
    """Fingerprint the ordered conversation and tool cells, independent of Arrow container metadata."""
    digest = sha256()
    for row in rows:
        digest.update(json.dumps(row, sort_keys=True, ensure_ascii=False).encode() + b"\n")
    return digest.hexdigest()


def load_training_dataset(path: Path, recipe: dict) -> DatasetDict:
    loaded, preprocessed = load_datasets_auto(
        [str(path)],
        test_size=recipe.get("test_size"),
        dataset_ratio=recipe.get("dataset_ratio"),
        conversation_field=recipe["conversation_field"],
        template_columns={"tools_field": recipe["tools_field"]},
    )
    if preprocessed:
        raise ValueError("The SFT recipe must receive raw conversations for the Qwen chat template")
    return loaded


def _training_rows(export: Path, contract: EpisodeContract) -> tuple[list[dict], list[dict], str]:
    manifest_bytes = (export / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["contract_sha256"] != contract_sha256(contract):
        raise ValueError("Export contract does not match the selected spectral contract")
    training_bytes = (export / "train.jsonl").read_bytes()
    training = manifest["rows"]["train"]
    if training["sha256"] != sha256(training_bytes).hexdigest():
        raise ValueError("Training JSONL differs from the verified export manifest")
    if manifest["rows"]["test"]["count"] or (export / "test.jsonl").stat().st_size:
        raise ValueError("Export only training demonstrations; SFT validation is split from training lineages")
    rows = [json.loads(line) for line in training_bytes.splitlines()]
    provenance = manifest["provenance"]
    if not rows or len(rows) != training["count"] or len(provenance) != len(rows):
        raise ValueError("Export has no training rows or its counts and provenance disagree")
    if any(entry["split"] != "train" or not entry["lineage_id"] for entry in provenance):
        raise ValueError("Every exported row must have a source training lineage")
    if len({entry["task_id"] for entry in provenance}) != len(rows):
        raise ValueError("Export provenance contains duplicate tasks")
    if any(
        set(row) != {"messages", "tools"}
        or row["tools"] != contract.tools
        or row["messages"][0] != {"role": "system", "content": contract.system_prompt}
        for row in rows
    ):
        raise ValueError("Export rows must use the selected system prompt and tool schemas")
    return rows, provenance, sha256(manifest_bytes).hexdigest()


def _audit_masked_row(row, process_row, collator, tokenizer) -> tuple[int, int, int]:
    tokenized = process_row(row)
    if not is_valid_example(tokenized):
        raise ValueError("Halo rejected a row at the recipe's max_length")
    messages = json.loads(row["messages"])
    calls = [
        {"name": call["function"]["name"], "arguments": json.loads(call["function"]["arguments"])}
        for message in messages
        if message["role"] == "assistant"
        for call in message.get("tool_calls") or []
    ]
    batch = collator([tokenized])
    labels = [token for token in batch["labels"][0].tolist() if token != LABEL_IGNORE_INDEX]
    trained = tokenizer.decode(labels, skip_special_tokens=False)
    trained_calls = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", trained, flags=re.DOTALL)
    if not calls or [json.loads(call) for call in trained_calls] != calls:
        raise ValueError("Halo's assistant-only labels did not preserve all Qwen tool calls")
    if "<tool_response>" in trained or "</tool_response>" in trained:
        raise ValueError("Halo's assistant-only labels included a tool response")
    return len(tokenized["input_ids"]), len(labels), len(calls)


def build_sft_dataset(
    export: Path,
    tokenizer_dir: Path,
    output: Path,
    contract_version: SpectralContractVersion,
    validation_lineages: int,
) -> dict:
    if output.exists():
        raise FileExistsError(output)
    contract = build_contract(contract_version)
    rows, provenance, manifest_digest = _training_rows(export, contract)
    lineages = {entry["lineage_id"] for entry in provenance}
    if not 0 < validation_lineages < len(lineages):
        raise ValueError("Reserve at least one lineage each for SFT training and validation")
    ranked = sorted(lineages, key=lambda lineage: (sha256(f"halo-eeg-sft:{lineage}".encode()).digest(), lineage))
    validation = set(ranked[:validation_lineages])
    splits: dict[str, list[dict]] = {"train": [], "test": []}
    for row, entry in zip(rows, provenance, strict=True):
        split = "test" if entry["lineage_id"] in validation else "train"
        # Arrow would otherwise merge the schemas of different tools, adding null properties.
        splits[split].append({name: json.dumps(value, ensure_ascii=False) for name, value in row.items()})

    recipe_bytes = RECIPE.read_bytes()
    recipe = yaml.safe_load(recipe_bytes)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    tokenizer.padding_side = "right"
    model = AutoConfig.from_pretrained(tokenizer_dir, local_files_only=True)
    generation = GenerationConfig.from_pretrained(tokenizer_dir, local_files_only=True)
    eos = resolve_eos_token_ids(tokenizer, model, generation)
    process_row = build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=recipe["max_length"],
        conversation_field=recipe["conversation_field"],
        tools_field=recipe["tools_field"],
        eos_token_ids=eos,
    )
    collator = DataCollatorForCompletionOnlyLM(
        recipe["assistant_message_template"],
        tokenizer=tokenizer,
        eos_token_ids=eos,
        train_on_last_assistant_only=recipe["train_on_last_assistant_only"],
    )
    report = {
        "export_manifest_sha256": manifest_digest,
        "contract_sha256": contract_sha256(contract),
        "recipe_sha256": sha256(recipe_bytes).hexdigest(),
        "recipe_model_revision": recipe["model_revision"],
        "tokenizer_files_sha256": {
            path.name: sha256(path.read_bytes()).hexdigest()
            for name in (
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
            )
            if (path := tokenizer_dir / name).is_file()
        },
        "validation_lineage_ids": sorted(validation),
        "splits": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        staged = Path(scratch) / "dataset"
        DatasetDict({name: Dataset.from_list(data) for name, data in splits.items()}).save_to_disk(staged)
        loaded = load_training_dataset(staged, recipe)
        for split, expected in splits.items():
            if loaded[split].to_list() != expected:
                raise ValueError(f"Saved DatasetDict changed the {split} training inputs")
            lengths: Counter[int] = Counter()
            completion_tokens = tool_calls = 0
            for number, row in enumerate(loaded[split], start=1):
                try:
                    length, completion_count, calls = _audit_masked_row(row, process_row, collator, tokenizer)
                except ValueError as error:
                    raise ValueError(f"SFT {split} row {number}: {error}") from error
                lengths[length] += 1
                completion_tokens += completion_count
                tool_calls += calls
            report["splits"][split] = {
                "rows": len(expected),
                "content_sha256": training_split_sha256(loaded[split]),
                "lineages": len(validation) if split == "test" else len(lineages - validation),
                "row_length_histogram": dict(sorted(lengths.items())),
                "assistant_label_tokens": completion_tokens,
                "assistant_tool_calls": tool_calls,
            }
        (staged / "eeg-preflight.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contract-version", choices=tuple(SYSTEM_PROMPTS), required=True)
    parser.add_argument("--validation-lineages", type=int, required=True)
    args = parser.parse_args()
    report = build_sft_dataset(
        args.export, args.tokenizer_dir, args.output, args.contract_version, args.validation_lineages
    )
    sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
