"""Single greedy replication on another architecture. Score only inside an offline container."""

import argparse
import json
from itertools import batched
from pathlib import Path

from projects.eeg.lab import program_run, program_score, task
from projects.eeg.lab import program_transfer as study

MODEL = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
REVISION = "ef287ce8b4b5f858eaf679e9d6402265beb8624f"
ARMS = ("base", "base_demo", "varied")
BATCH = 24


def requests(root):
    if study.lock(root) != json.loads(study.LOCK.read_bytes()):
        raise ValueError("Wrong follow-up lock")
    cases = study.design(root, study.SEED)
    for arm in ARMS:
        for mode in study.MODES:
            for case in cases:
                body = {
                    "messages": study.chat(case, mode, arm == "base_demo"),
                    "model": MODEL,
                    "revision": REVISION,
                    "max_new_tokens": program_run.CAP,
                    "do_sample": False,
                }
                yield program_run.key(case, arm, 1, body) | {"mode": mode}, body


def emit(root, path):
    # Mount only prompts on the inference node, never the fixed measurement files or answers.
    with path.open("x") as f:
        for key, body in requests(root):
            f.write(task.encode([key, body]) + "\n")


def generate(prompts, adapter, path):
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, token=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 11
    base = (
        AutoModelForImageTextToText.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.bfloat16, token=False, attn_implementation="sdpa"
        )
        .to("cuda")
        .eval()
    )
    jobs = list(map(json.loads, prompts.read_bytes().splitlines()))
    if len(jobs) != 1296 or any(k["request_sha256"] != task.fingerprint(body) for k, body in jobs):
        raise ValueError("Incomplete or corrupt prompts")
    with path.open("x") as stream, torch.inference_mode():
        for arm in ARMS:
            model = PeftModel.from_pretrained(base, adapter, local_files_only=True).eval() if arm == "varied" else base
            for batch in batched((j for j in jobs if j[0]["arm"] == arm), BATCH):
                strings = [
                    tokenizer.apply_chat_template(body["messages"], tokenize=False, add_generation_prompt=True)
                    for _, body in batch
                ]
                inputs = tokenizer(strings, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
                answers = model.generate(
                    input_ids=inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    max_new_tokens=program_run.CAP,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
                answers = answers[:, inputs.input_ids.size(1) :].tolist()
                for (meta, _), tokens in zip(batch, answers, strict=True):
                    stop = tokenizer.eos_token_id in tokens
                    if stop:
                        tokens = tokens[: tokens.index(tokenizer.eos_token_id)]
                    text = tokenizer.decode(tokens, skip_special_tokens=False)
                    stream.write(task.encode(meta | {"text": text, "finish": "stop" if stop else "length"}) + "\n")
                stream.flush()


def score(root, answers):
    rows = list(program_run.verify(answers, requests(root)))
    panels = program_score._design(study.design(root, study.SEED))
    report = {}
    for mode in study.MODES:
        report[mode] = {}
        for arm in ARMS:
            outputs = {row["id"]: row for row in rows if row["mode"] == mode and row["arm"] == arm}
            report[mode][arm] = {}
            for panel, pairs in panels.items():
                totals, _ = program_score._arm(pairs, {1: outputs}, True, {})
                report[mode][arm][panel] = totals
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["emit", "generate", "score"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--answers", type=Path)
    opts = parser.parse_args()
    if opts.action == "emit":
        emit(opts.root, opts.output)
    elif opts.action == "generate":
        generate(opts.prompts, opts.adapter, opts.output)
    else:
        with opts.output.open("x") as stream:
            json.dump(score(opts.root, opts.answers), stream, sort_keys=True, indent=2)
            stream.write("\n")
