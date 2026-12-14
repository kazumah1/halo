"""Frozen second-backbone test. Generate inert text separately and score only in the offline evaluator."""

import argparse
import json
import sys
from collections import Counter
from hashlib import file_digest
from itertools import batched
from pathlib import Path

from projects.eeg.lab import ministral_eval as model
from projects.eeg.lab import (
    ministral_general,
    notes_study,
    program_audit,
    program_blind,
    program_run,
    program_score,
    program_train,
    program_varied,
    run,
    task,
)
from projects.eeg.lab import program_transfer as study

LOCK = study.LOCK.with_name("confirm-lock.json")
AUTHORS = ("revision", "replica")
WEIGHTS = "b6f569a8047a3bf3c2a8abeb4fbfcc7bfad2b48050449db3c43737d739db4dbc"
CONFIG = "8e003a451d2d30e82721c0c2290f9633a1660e4b24a24615b1138b9ff44d14cc"
BATCH = 32


def jobs(pairs, general):
    for arm in model.ARMS:
        for i, seed in enumerate(run.SEEDS, 1):
            for group, cases, cap in (
                ("sql", notes_study.cases(pairs), program_run.CAP),
                ("general", general if arm != "base_demo" else [], 128),
            ):
                for c in cases:
                    chat = study.chat(c, "dictionary", arm == "base_demo") if group == "sql" else c["messages"]
                    body = {
                        "messages": chat,
                        "model": model.MODEL,
                        "revision": model.REVISION,
                        "max_new_tokens": cap,
                        "seed": seed,
                        "temperature": 0.2,
                        "top_k": 0,
                        "top_p": 1.0,
                        "do_sample": True,
                    }
                    yield program_run.key(c, arm, i, body) | {"group": group}, body


def design():
    pairs = notes_study.load(AUTHORS)
    general = ministral_general.cases()
    return pairs, general


def lock():
    pairs, general = design()
    return {
        "pairs": task.fingerprint(pairs),
        "general": task.fingerprint(general),
        "inputs": task.fingerprint(list(jobs(pairs, general))),
        "parser": notes_study.freeze(pairs)["parser"],
        "weights": WEIGHTS,
        "config": CONFIG,
        "batch": BATCH,
    }


def audit():
    pairs, _ = design()
    cases = notes_study.cases(pairs)
    if len({c["question"] for c in cases}) != 64:
        raise ValueError("Repeated request")
    other = {
        "varied": [c for _, c, _ in program_varied.examples()],
        "program": [c for _, c, _ in program_train.examples()],
        "previous": notes_study.cases(notes_study.load()) + list(program_blind.cases(study.SEED)),
    }
    profiles = list(map(program_audit._profile, cases))
    result = {k: program_audit._overlap(list(map(program_audit._profile, v)), profiles) for k, v in other.items()}
    result["positive"] = program_audit._control(cases)
    result["swapped"] = program_audit._control(cases, swapped=True)
    return result


def generate(adapter, path, *, requests=None, retrained_sha256=None):
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    for name, digest in (
        ("adapter_config.json", CONFIG),
        ("adapter_model.safetensors", WEIGHTS if retrained_sha256 is None else retrained_sha256),
    ):
        with (adapter / name).open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("Different adapter")
    tok = AutoTokenizer.from_pretrained(model.MODEL, revision=model.REVISION, token=False)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 11
    net = (
        AutoModelForImageTextToText.from_pretrained(
            model.MODEL, revision=model.REVISION, token=False, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to("cuda")
        .eval()
    )
    if requests is None:
        requests = list(jobs(*design()))
    with path.open("x") as out, torch.inference_mode():
        for arm in model.ARMS:
            if arm == "varied":
                net = PeftModel.from_pretrained(net, adapter, local_files_only=True).eval()
            for i, seed in enumerate(run.SEEDS, 1):
                for group in ("sql", "general"):
                    selected = [
                        (m, b) for m, b in requests if (m["arm"], m["repetition"], m["group"]) == (arm, i, group)
                    ]
                    torch.manual_seed(seed)
                    for batch in batched(selected, BATCH):
                        prompts = [
                            tok.apply_chat_template(b["messages"], tokenize=False, add_generation_prompt=True)
                            for m, b in batch
                        ]
                        inputs = tok(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
                        options = {
                            k: v for k, v in batch[0][1].items() if k not in ("model", "revision", "seed", "messages")
                        }
                        answers = net.generate(
                            input_ids=inputs.input_ids,
                            attention_mask=inputs.attention_mask,
                            use_cache=True,
                            pad_token_id=tok.pad_token_id,
                            **options,
                        )
                        for (key, _), tokens in zip(
                            batch, answers[:, inputs.input_ids.size(1) :].tolist(), strict=True
                        ):
                            stop = tok.eos_token_id in tokens
                            if stop:
                                tokens = tokens[: tokens.index(tok.eos_token_id)]
                            text = tok.decode(tokens, skip_special_tokens=False)
                            out.write(task.encode(key | {"text": text, "finish": "stop" if stop else "length"}) + "\n")
                        out.flush()
                    if selected:
                        sys.stdout.write(f"{arm} {seed} {group} {len(selected)}\n")


def score(path):
    pairs, general = design()
    arms = (*model.ARMS, "parser")
    records = {arm: {i: {} for i in (1, 2, 3)} for arm in arms}
    probes = {c["id"]: c for c in general}
    checks = {arm: {c["category"]: Counter() for c in general} for arm in ("base", "varied")}
    for row in program_run.verify(path, jobs(pairs, general)):
        arm = row["arm"]
        if row["group"] == "sql":
            records[arm][row["repetition"]][row["id"]] = row
        else:
            c = probes[row["id"]]
            checks[arm][c["category"]].update(
                total=1, correct=ministral_general.grade(c, row["text"]), truncated=row["finish"] == "length"
            )
    for c in notes_study.cases(pairs):
        sql = notes_study.scripted(c)
        for rep in records["parser"].values():
            rep[c["id"]] = {"text": sql, "finish": "stop" if sql else "abstain"}
    cache = {}
    results = {arm: program_score._arm(pairs, reps, True, cache) for arm, reps in records.items()}
    scores = {k: v[1] for k, v in results.items()}
    comparisons = program_score._comparisons(pairs, scores | {"program": scores["parser"]}, "varied")
    comparisons["varied_minus_parser"] = comparisons.pop("varied_minus_program")
    return {"arms": {k: v[0] for k, v in results.items()}, "general": checks, "comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["generate", "score", "audit"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--retrained-sha256")
    args = parser.parse_args()
    if lock() != json.loads(LOCK.read_bytes()):
        raise ValueError("Panel or controls changed")
    if args.mode == "generate":
        generate(args.adapter, args.path, retrained_sha256=args.retrained_sha256)
    else:
        sys.stdout.write(
            json.dumps(score(args.path) if args.mode == "score" else audit(), indent=2, sort_keys=True) + "\n"
        )
