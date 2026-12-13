"""Independent of EEG. Check instruction and math content with an explicit final answer field."""

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from random import Random

import requests

from projects.eeg.transfer_study.general import ALIASES


def questions():
    rng = Random(931817)
    for _ in range(32):
        letters = rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", 6)
        codes = [letter + str(rng.randint(100, 999)) for letter in letters]
        yield (
            "instructions",
            "List the last, third and first codes in that order separated by slashes and no spaces. "
            + " ".join(codes),
            "/".join((codes[5], codes[2], codes[0])),
        )
        a, b, c, d = rng.randint(12, 38), rng.randint(13, 75), rng.randint(2, 84), rng.randint(7, 48)
        yield (
            "arithmetic",
            f"A store starts with {a} cases containing {b} jars each. It sells {c} jars and receives {d} loose jars. How many jars does it have now? Give the integer without commas.",
            str(a * b - c + d),
        )


def grade(choice, expected):
    text = (choice["message"].get("content") or "").strip()
    return bool(
        text
        and choice["finish_reason"] == "stop"
        and not choice["message"].get("tool_calls")
        and text.splitlines()[-1].strip() == "FINAL=" + expected
    )


def run(url, output):
    headers = {}
    if re.fullmatch(r"https://[a-f0-9]{24}--8000\.hf\.jobs/v1", url):
        headers = {"Authorization": "Bearer " + os.environ["EEG_HF_JOB_TOKEN"]}
    elif url != "http://127.0.0.1:8000/v1":
        raise ValueError("Use loopback or a protected job")

    def score(item):
        index, (kind, question, expected) = item
        prompt = (
            question
            + " You may explain briefly. End with a line containing only FINAL= followed immediately by your answer."
        )
        values = {}
        for name in ["base", "candidate"] if index % 4 < 2 else ["candidate", "base"]:
            model = ALIASES[name]
            r = requests.post(
                url + "/chat/completions",
                headers=headers,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "seed": 1042,
                    "max_tokens": 512,
                },
                allow_redirects=False,
                timeout=100,
            )
            r.raise_for_status()
            body = r.json()
            if body["model"] != model or len(body["choices"]) != 1:
                raise ValueError("Wrong generation")
            choice = body["choices"][0]
            values[name] = {
                "pass": grade(choice, expected),
                "finish": choice["finish_reason"],
                "sha256": sha256(json.dumps(choice, sort_keys=True).encode()).hexdigest(),
                "reply": choice["message"]["content"],
            }
        return {"id": index, "kind": kind, "question": prompt, "expected": expected, "outputs": values}

    with ThreadPoolExecutor(3) as pool:
        records = list(pool.map(score, enumerate(questions())))
    with output.open("x") as f:
        json.dump(records, f, indent=2)
    for kind in ["instructions", "arithmetic"]:
        for model in ["base", "candidate"]:
            rows = [r["outputs"][model] for r in records if r["kind"] == kind]
            sys.stdout.write(f"{kind} {model} {sum(row['pass'] for row in rows)}/{len(rows)}\n")


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
