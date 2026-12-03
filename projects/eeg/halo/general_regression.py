"""Freeze and score Halo's paired four-subject MMLU regression diagnostic."""

import argparse
import asyncio
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from halo.entrypoints.generic_env_eval import run_generic_env_eval
from halo.env import env_str
from halo.environments.tasks.qa import ExamQAEnvironment, extract_multiple_choice, render_choices
from halo.log import configure_cli_logging
from projects.eeg.evaluation.matched_comparison import BOOTSTRAP_DRAWS, exact_sign_test, paired_difference
from projects.eeg.halo.serving_provenance import PROVENANCE_KEY, checkpoint_provenance, verify_served_checkpoint
from projects.eeg.halo.sft_checkpoint import verify_pilot_adapter
from scripts.environments.inference.eval_env import parse_args

REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
DATASET_SHA256 = "7c7884e7b2f7cc47c8468371ef75727a7701e1334904f5e99c961f00542b7809"
SUBJECTS = {
    "conceptual_physics": "c66a861048a25f96baa59517b613c3ed1a26abf4d7717ae5aab2da29bac7fa70",
    "formal_logic": "a9f917e01461be6ef71bf32248bf10c3a0580d2fef641255b265131bf29d876c",
    "high_school_macroeconomics": "a0f2d6a33352452442a13ffb947ab04dcf16513e87bee7c52e8957c2bc761a4c",
    "high_school_world_history": "abc9b0182e7cdd19ef7b70ec9734f62436f99e76c740c67f41155611eccbcd7d",
}
ROWS_PER_SUBJECT = 25


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, data: dict) -> None:
    with path.open("x") as handle:
        handle.write(json.dumps(data, indent=2, sort_keys=True) + "\n")


def freeze(source: Path, output: Path) -> None:
    """Select a fixed balanced sample from verified parquet files."""
    rows = []
    for subject, digest in SUBJECTS.items():
        path = source / subject / "test-00000-of-00001.parquet"
        if _sha256(path.read_bytes()) != digest:
            raise ValueError(f"Unexpected MMLU source bytes for {subject}")
        population = pq.read_table(path, columns=["question", "choices", "answer"]).to_pylist()
        ranked = sorted(range(len(population)), key=lambda i: _sha256(f"halo-eeg-mmlu-v1:{subject}:{i}".encode()))
        selected = sorted(ranked[:ROWS_PER_SUBJECT])
        if len(selected) != ROWS_PER_SUBJECT:
            raise ValueError(f"Insufficient source rows for {subject}")
        for index in selected:
            case = population[index]
            if len(case["choices"]) != 4 or type(case["answer"]) is not int or not 0 <= case["answer"] < 4:
                raise ValueError(f"Invalid multiple-choice case {subject}:{index}")
            rows.append(
                {
                    "id": f"{subject}:{index}",
                    "subject": subject,
                    "prompt": case["question"],
                    "choices": case["choices"],
                    "answer": case["answer"],
                }
            )

    encoded = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    if _sha256(encoded) != DATASET_SHA256:
        raise ValueError("Rebuild does not match the pinned MMLU sample")
    output.mkdir(parents=True)
    (output / "mmlu.jsonl").write_bytes(encoded)
    _write_json(
        output / "freeze.json",
        {
            "source": "cais/mmlu",
            "revision": REVISION,
            "split": "test",
            "source_sha256": SUBJECTS,
            "dataset_sha256": _sha256(encoded),
            "case_ids": [row["id"] for row in rows],
        },
    )


def _classify(row: dict, assistant: dict, answer: str) -> dict:
    letter = extract_multiple_choice(assistant.get("content") or "")
    completed = row["info"]["completed"]
    if type(completed) is not bool:
        raise ValueError(f"Invalid completion flag for {row['id']}")
    scored = completed and letter == answer
    if row.get("success") is not scored:
        raise ValueError(f"Native verdict differs from trajectory for {row['id']}")
    if (row.get("stats") or {}).get("length_capped"):
        status = "length_capped"
    elif assistant.get("tool_calls"):
        status = "unexpected_tool_call"
    elif not completed:
        status = "incomplete"
    elif letter is None:
        status = "unparsed"
    elif letter not in "ABCD":
        status = "choice_not_offered"
    else:
        status = "correct" if scored else "parsed_wrong"
    return {"correct": scored, "letter": letter, "status": status}


def _read_run(path: Path, cases: list[dict], provenance: dict, alias: str, max_tokens: int) -> tuple[dict, dict, str]:
    data = path.read_bytes()
    metadata, *episodes = [json.loads(line) for line in data.splitlines()]
    rollout = metadata.get("rollout", {})
    system = ExamQAEnvironment.EXAM_SYSTEM_PROMPT.format(search_instruction="")
    if (
        metadata.get("type"),
        metadata.get("env_type"),
        metadata.get("num_samples"),
        metadata.get("max_turns"),
        rollout.get("backend"),
        rollout.get("temperature"),
        rollout.get("max_tokens"),
        metadata.get("system_prompt"),
    ) != ("meta", "exam_qa", 1, 1, "vllm", 0, max_tokens, system) or metadata.get("tools"):
        raise ValueError(f"Unexpected native exam settings in {path}")

    serving = metadata.get(PROVENANCE_KEY, {})
    if (
        any(serving.get(key) != value for key, value in provenance.items())
        or not re.fullmatch(r"[a-f0-9]{64}", serving.get("endpoint_sha256", ""))
        or not re.fullmatch(r"0\.32\.\d+", serving.get("vllm_version", ""))
        or metadata.get("mmlu_request_overlay") != {}
        or metadata.pop("model") != alias
        or rollout.pop("model_name") != alias
    ):
        raise ValueError(f"Native exam provenance differs from the verified serving identity in {path}")

    if len(cases) != len(episodes):
        raise ValueError(f"Native trajectory count differs from the freeze in {path}")
    results = {}
    for index, (case, row) in enumerate(zip(cases, episodes, strict=True)):
        case_id = case["id"]
        if (row.get("type"), row.get("index"), row.get("id"), row.get("group"), row.get("sample_index")) != (
            "episode",
            index,
            case_id,
            case["subject"],
            0,
        ):
            raise ValueError(f"Native trajectory is missing or out of order for {case_id}")
        expected_prompt = case["prompt"] + "\n\nChoices:\n" + render_choices(case["choices"])
        messages = row.get("messages", [])
        if (
            row.get("generation_error")
            or [message.get("role") for message in messages[:3]] != ["system", "user", "assistant"]
            or messages[0]["content"] != system
            or messages[1]["content"] != expected_prompt
        ):
            raise ValueError(f"Invalid native exam trajectory for {case_id}")
        assistant = messages[2]
        call_ids = {call["id"] for call in assistant.get("tool_calls") or ()}
        if any(reply.get("role") != "tool" or reply.get("tool_call_id") not in call_ids for reply in messages[3:]):
            raise ValueError(f"Invalid native exam tool result for {case_id}")
        if call_ids and row["info"]["completed"]:
            raise ValueError(f"Native exam cannot finish with an unexpected tool call for {case_id}")
        answer = "ABCD"[case["answer"]]
        results[case_id] = _classify(row, assistant, answer)

    metadata.pop("dataset")
    return metadata, results, _sha256(data)


def _load_frozen(frozen: Path) -> list[dict]:
    identity = json.loads((frozen / "freeze.json").read_text())
    encoded = (frozen / "mmlu.jsonl").read_bytes()
    if (
        _sha256(encoded) != DATASET_SHA256
        or identity["dataset_sha256"] != DATASET_SHA256
        or identity["revision"] != REVISION
        or identity["source_sha256"] != SUBJECTS
    ):
        raise ValueError("MMLU dataset failed the freeze identity check")
    cases = [json.loads(line) for line in encoded.splitlines()]
    if [case["id"] for case in cases] != identity["case_ids"]:
        raise ValueError("MMLU freeze case IDs differ from the dataset")
    return cases


def compare(
    frozen: Path, base: Path, trained: Path, bundle: Path, digest: str, base_alias: str, max_tokens: int = 64
) -> dict:
    """Check both native trajectory archives and compute paired differences."""
    cases = _load_frozen(frozen)
    receipt = verify_pilot_adapter(bundle, digest)
    provenance = checkpoint_provenance(receipt, digest, base_alias)
    trained_alias = provenance["adapter_alias"]
    base_settings, base_results, base_digest = _read_run(base, cases, provenance, base_alias, max_tokens)
    trained_settings, trained_results, trained_digest = _read_run(
        trained, cases, provenance, trained_alias, max_tokens
    )
    if base_alias == trained_alias or base_settings != trained_settings:
        raise ValueError("The two native exam runs must be distinct and use matched settings")

    subjects = {case["id"]: case["subject"] for case in cases}
    base_scores = {i: int(result["correct"]) for i, result in base_results.items()}
    trained_scores = {i: int(result["correct"]) for i, result in trained_results.items()}
    diffs = {case_id: trained_scores[case_id] - score for case_id, score in base_scores.items()}
    paired = paired_difference(diffs, subjects, seed=0, draws=BOOTSTRAP_DRAWS)
    gains = sum(diff == 1 for diff in diffs.values())
    losses = sum(diff == -1 for diff in diffs.values())
    valid = {"correct", "parsed_wrong"}
    jointly_parsed = [
        i for i in subjects if base_results[i]["status"] in valid and trained_results[i]["status"] in valid
    ]
    return {
        "dataset_sha256": DATASET_SHA256,
        "max_tokens": max_tokens,
        "serving": base_settings[PROVENANCE_KEY],
        "trajectory_sha256": {"base": base_digest, "trained": trained_digest},
        "base_correct": sum(base_scores.values()),
        "trained_correct": sum(trained_scores.values()),
        "paired_gains": gains,
        "paired_losses": losses,
        "paired_loss_causes": dict(Counter(trained_results[i]["status"] for i, diff in diffs.items() if diff == -1)),
        "paired_gain_causes": dict(Counter(base_results[i]["status"] for i, diff in diffs.items() if diff == 1)),
        "exact_p_value": exact_sign_test(gains, losses),
        "accuracy_difference": paired["mean_difference"],
        "case_bootstrap_interval": paired["case_bootstrap_interval"],
        "subject_bootstrap_interval": paired["recording_bootstrap_interval"],
        "outcomes": {
            arm: dict(Counter(result["status"] for result in results.values()))
            for arm, results in (("base", base_results), ("trained", trained_results))
        },
        "predicted_letters": {
            arm: dict(Counter(result["letter"] or "none" for result in results.values()))
            for arm, results in (("base", base_results), ("trained", trained_results))
        },
        "jointly_parsed": {
            "cases": len(jointly_parsed),
            "base_correct": sum(base_scores[i] for i in jointly_parsed),
            "trained_correct": sum(trained_scores[i] for i in jointly_parsed),
        },
        "case_diagnostics": {i: {"base": base_results[i], "trained": trained_results[i]} for i in subjects},
        "by_subject": {
            subject: {
                "cases": sum(s == subject for s in subjects.values()),
                "base_correct": sum(base_scores[i] for i, s in subjects.items() if s == subject),
                "trained_correct": sum(trained_scores[i] for i, s in subjects.items() if s == subject),
            }
            for subject in SUBJECTS
        },
    }


def run(args: argparse.Namespace) -> None:
    """Run both native arms against one checkpoint-backed endpoint."""
    if json.loads(env_str("HALO_EVAL_EXTRA_BODY") or "{}") != {}:
        raise ValueError("The MMLU diagnostic requires an empty HALO_EVAL_EXTRA_BODY")
    _load_frozen(args.frozen)
    receipt = verify_pilot_adapter(args.bundle, args.receipt_sha256)
    provenance = checkpoint_provenance(receipt, args.receipt_sha256, args.base_alias)
    args.output.mkdir(parents=True)
    deployment = None
    for arm, alias in (("base", args.base_alias), ("trained", provenance["adapter_alias"])):
        native = parse_args(
            argv=[
                "--env_type",
                "exam_qa",
                "--dataset",
                str(args.frozen / "mmlu.jsonl"),
                "--id_field",
                "id",
                "--context_fields",
                "choices",
                "--group_by",
                "subject",
                "--num_examples",
                "0",
                "--num_samples",
                "1",
                "--max_turns",
                "1",
                "--temperature",
                "0",
                "--max_tokens",
                str(args.max_tokens),
                "--max_workers",
                "4",
                "--base_url",
                args.base_url,
                "--model",
                alias,
                "--save_trajectories",
                str(args.output / f"{arm}.jsonl"),
            ]
        )
        native.checkpoint_bundle = args.bundle
        native.checkpoint_receipt_sha256 = args.receipt_sha256
        native.checkpoint_base_alias = args.base_alias
        observed = asyncio.run(verify_served_checkpoint(native, identify_server=True))
        if deployment is not None and deployment != observed:
            raise ValueError("Serving identity changed between diagnostic arms")
        deployment = observed
        run_generic_env_eval(native, trajectory_metadata={PROVENANCE_KEY: observed, "mmlu_request_overlay": {}})
    if asyncio.run(verify_served_checkpoint(native, identify_server=True)) != deployment:
        raise ValueError("Serving identity changed during diagnostic scoring")
    report = compare(
        args.frozen,
        args.output / "base.jsonl",
        args.output / "trained.jsonl",
        args.bundle,
        args.receipt_sha256,
        args.base_alias,
        args.max_tokens,
    )
    _write_json(args.output / "paired-report.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("freeze")
    build.add_argument("--source", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    live = commands.add_parser("run")
    live.add_argument("--base-url", required=True)
    report = commands.add_parser("compare")
    report.add_argument("--base", type=Path, required=True)
    report.add_argument("--trained", type=Path, required=True)
    for command in (live, report):
        command.add_argument("--frozen", type=Path, required=True)
        command.add_argument("--bundle", type=Path, required=True)
        command.add_argument("--receipt-sha256", required=True)
        command.add_argument("--base-alias", required=True)
        command.add_argument("--max-tokens", type=int, choices=(64, 512), default=64)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.source, args.output)
    elif args.command == "run":
        configure_cli_logging()
        run(args)
    else:
        _write_json(
            args.output,
            compare(
                args.frozen,
                args.base,
                args.trained,
                args.bundle,
                args.receipt_sha256,
                args.base_alias,
                args.max_tokens,
            ),
        )


if __name__ == "__main__":
    main()
