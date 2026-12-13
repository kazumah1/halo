"""Small unforced non-EEG regression screen. Never execute proposed calls."""

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from random import Random

import requests

from projects.eeg.halo.forced_choice import DATASET
from projects.eeg.transfer_study.report import CANDIDATE, ORIGINAL

ALIASES = {"base": "eeg-base", "original": "eeg-sft-" + ORIGINAL, "candidate": "eeg-sft-" + CANDIDATE}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {field: {"type": "string"}},
                "required": [field],
                "additionalProperties": False,
            },
        },
    }
    for name, description, field in [
        ("lookup_parcel", "Look up the delivery status of a shipment", "tracking_id"),
        ("find_book", "Find library locations for a given book", "title"),
        ("room_calendar", "Retrieve the schedule of a room", "room"),
    ]
]


def cases(dataset):
    raw = dataset.read_bytes()
    if sha256(raw).hexdigest() != DATASET:
        raise ValueError("Expected pinned MMLU sample")
    for row in map(json.loads, raw.splitlines()):
        options = "\n".join(f"{key}. {answer}" for key, answer in zip("ABCD", row["choices"], strict=True))
        yield (
            "knowledge",
            row["prompt"] + "\n" + options + "\nRespond with just the correct letter A, B, C or D.",
            "ABCD"[row["answer"]],
        )
    rng = Random(731217)
    for i in range(24):
        a, b, c = rng.randint(5, 25), rng.randint(11, 45), rng.randint(1, 42)
        prompt = f"A warehouse has {a} full cartons of {b} mugs each. After shipping {c} individual mugs it gets {a + 1} more individual mugs. How many are there now? Reply with only the integer."
        yield "arithmetic", prompt, str(a * b - c + a + 1)
        codes = [f"{letter}{rng.randrange(100, 999)}" for letter in "HBZWQC"]
        yield (
            "instructions",
            ("Return just the second, last, then first code separated by a slash, without spaces. " + " ".join(codes)),
            "/".join([codes[1], codes[-1], codes[0]]),
        )
        name, field, text = [
            ("lookup_parcel", "tracking_id", f"Where is parcel {codes[2]} right now?"),
            ("find_book", "title", f"Which library has the book titled {codes[2]}?"),
            ("room_calendar", "room", f"What is on the schedule for room {codes[2]}?"),
        ][i % 3]
        yield "tools", text + " Use the provided tool once.", (name, {field: codes[2]})


def grade(kind, expected, choice):
    message = choice["message"]
    calls = message.get("tool_calls") or []
    if kind != "tools":
        return choice["finish_reason"] == "stop" and not calls and (message.get("content") or "").strip() == expected
    if len(calls) != 1 or choice["finish_reason"] != "tool_calls":
        return False
    try:
        action = calls[0]["function"]
        return (action["name"], json.loads(action["arguments"])) == expected
    except (ValueError, TypeError, KeyError):
        return False


def run(dataset, url, output, repeat=None):
    if re.fullmatch(r"https://[a-f0-9]{24}--8000\.hf\.jobs/v1", url):
        headers = {"Authorization": "Bearer " + os.environ["EEG_HF_JOB_TOKEN"]}
    elif url == "http://127.0.0.1:8000/v1":
        headers = {}
    else:
        raise ValueError("Require loopback or protected server")
    cards = requests.get(url + "/models", headers=headers, timeout=15, allow_redirects=False)
    cards.raise_for_status()
    ids = {r["id"]: r for r in cards.json()["data"]}
    if ids["eeg-base"]["root"] != "Qwen/Qwen3-4B-Instruct-2507" or any(
        ids[ALIASES[k]]["parent"] != "eeg-base" for k in ["original", "candidate"]
    ):
        raise ValueError("Unexpected cards")

    def predict(indexed):
        i, (kind, prompt, expected) = indexed
        outcomes = {}
        order = list(ALIASES)
        for key in order[i % 3 :] + order[: i % 3]:
            payload = {
                "model": ALIASES[key],
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "seed": 1042,
                "max_tokens": 256,
            }
            if kind == "tools":
                payload.update(tools=TOOLS, tool_choice="auto")
            reply = requests.post(
                url + "/chat/completions", headers=headers, json=payload, timeout=100, allow_redirects=False
            )
            reply.raise_for_status()
            body = reply.json()
            if body["model"] != ALIASES[key] or len(body["choices"]) != 1:
                raise ValueError("Reply provenance mismatch")
            choice = body["choices"][0]
            if choice["finish_reason"] not in ("length", "stop", "tool_calls"):
                raise ValueError("Unexpected finish")
            if repeat is not None:
                with repeat.open("a") as log:
                    log.write(json.dumps({"kind": kind, "expected": expected, "choice": choice}) + "\n")
            outcomes[key] = {
                "passed": grade(kind, expected, choice),
                "finish": choice["finish_reason"],
                "sha256": sha256(json.dumps(choice, sort_keys=True).encode()).hexdigest(),
            }
        return {"id": i, "kind": kind, "outcomes": outcomes}

    items = cases(dataset)
    if repeat is not None:
        repeat.touch(mode=0o600, exist_ok=False)
        items = (item for item in items if item[0] in ("instructions", "arithmetic"))
    with ThreadPoolExecutor(4) as pool:
        records = list(pool.map(predict, enumerate(items)))
    summary = {}
    for kind in sorted({r["kind"] for r in records}):
        rows = [r["outcomes"] for r in records if r["kind"] == kind]
        summary[kind] = {"count": len(rows)}
        for model in ALIASES:
            summary[kind][model] = {
                "passed": sum(r[model]["passed"] for r in rows),
                "capped": sum(r[model]["finish"] == "length" for r in rows),
                "wins_vs_base": sum(r[model]["passed"] and not r["base"]["passed"] for r in rows),
                "losses_vs_base": sum(not r[model]["passed"] and r["base"]["passed"] for r in rows),
            }
    with output.open("x") as stream:
        json.dump(
            {"aliases": ALIASES, "mmlu": DATASET, "summary": summary, "records": records},
            stream,
            sort_keys=True,
            indent=2,
        )
        stream.write("\n")
    sys.stdout.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeat", type=Path, help="Repeat synthetic text tasks and save exact responses here")
    run(**vars(parser.parse_args()))
