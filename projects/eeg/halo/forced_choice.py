"""Supplement the free-response diagnostic with greedy, one-letter multiple choice."""

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

import requests

DATASET = "7c7884e7b2f7cc47c8468371ef75727a7701e1334904f5e99c961f00542b7809"
RECEIPT = "b3cb2cd4535f56a2e7764bb91699d5ab3913c817117ad3878197136340681374"
MODELS = ("eeg-base", "eeg-sft-" + RECEIPT)
LETTERS = "ABCD"


def payload(item, offset, model):
    choices = item["choices"][offset:] + item["choices"][:offset]
    options = "\n".join(f"{k}. {v}" for k, v in zip(LETTERS, choices, strict=True))
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": "Choose the best answer. Reply with just its letter A, B, C or D."},
            {"role": "user", "content": item["prompt"] + "\n\n" + options},
        ],
        "seed": 1042,
        "temperature": 0,
        "max_tokens": 1,
        "structured_outputs": {"choice": list(LETTERS)},
    }


def decode(text, offset):
    if text not in list(LETTERS):
        raise ValueError("Expected a single constrained choice")
    return (LETTERS.index(text) + offset) % 4


def summarize(rows, predictions):
    if len(predictions) != len(rows) or any(len(row) != 4 for row in predictions):
        raise ValueError("Every question needs both models and both orders")
    outcomes = []
    for item, answers in zip(rows, predictions, strict=True):
        correct = [answer == item["answer"] for answer in answers]
        outcomes.append((item["subject"], correct, answers))
    report = {}
    for subject in ["all", *sorted({row[0] for row in outcomes})]:
        group = [(c, a) for s, c, a in outcomes if subject == "all" or s == subject]
        block = {"questions": len(group)}
        for label, indices in (("original", [0]), ("rotated", [2]), ("both", [0, 2])):
            pairs = [(all(c[i] for i in indices), all(c[i + 1] for i in indices)) for c, _ in group]
            block[label] = {
                "base": sum(b for b, _ in pairs),
                "trained": sum(t for _, t in pairs),
                "gains": sum(t and not b for b, t in pairs),
                "losses": sum(b and not t for b, t in pairs),
            }
        block["consistent_choice"] = {
            name: sum(a[i] == a[i + 2] for _, a in group) for i, name in enumerate(("base", "trained"))
        }
        report[subject] = block
    return report


def run(dataset, url, output):
    data = dataset.read_bytes()
    if sha256(data).hexdigest() != DATASET:
        raise ValueError("Expected the original frozen MMLU sample")
    rows = [json.loads(line) for line in data.splitlines()]
    headers = {}
    if re.fullmatch(r"https://[a-f0-9]{24}--8000\.hf\.jobs/v1", url):
        headers["Authorization"] = "Bearer " + os.environ["EEG_HF_JOB_TOKEN"]
    elif urlsplit(url).hostname not in {"localhost", "127.0.0.1", "::1"} or urlsplit(url).scheme != "http":
        raise ValueError("Use local serving or a protected job")
    response = requests.get(url + "/models", headers=headers, timeout=10, allow_redirects=False)
    response.raise_for_status()
    cards = {card["id"]: card for card in response.json()["data"]}
    if cards[MODELS[0]]["root"] != "Qwen/Qwen3-4B-Instruct-2507" or cards[MODELS[1]]["parent"] != MODELS[0]:
        raise ValueError("Unexpected model aliases")

    def predict(index):
        answers = {}
        for offset in (0, 2):
            for i in (index % 2, 1 - index % 2):
                reply = requests.post(
                    url + "/chat/completions",
                    json=payload(rows[index], offset, MODELS[i]),
                    headers=headers,
                    timeout=45,
                    allow_redirects=False,
                )
                reply.raise_for_status()
                body = reply.json()
                if body["model"] != MODELS[i] or body["usage"]["completion_tokens"] != 1:
                    raise ValueError("Model or completion length differs from the diagnostic protocol")
                answers[offset + i] = decode(body["choices"][0]["message"]["content"], offset)
        return [answers[i] for i in range(4)]

    with ThreadPoolExecutor(max_workers=2) as pool:
        predictions = list(pool.map(predict, range(len(rows))))
    report = {
        "dataset_sha256": DATASET,
        "receipt_sha256": RECEIPT,
        "seed": 1042,
        "temperature": 0,
        "max_tokens": 1,
        "choice_offsets": [0, 2],
        "predictions_sha256": sha256(json.dumps(predictions).encode()).hexdigest(),
        "results": summarize(rows, predictions),
    }
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    sys.stdout.write(json.dumps(report["results"]["all"]) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.dataset, args.base_url, args.output)
