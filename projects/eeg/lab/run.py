"""Matched one-response inference on frozen panels. Archive verbatim output before grading."""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import requests

from projects.eeg.lab.panels import audit, digest, requests_for, training_index
from projects.eeg.lab.task import encode, fingerprint

SEEDS = (1042, 1043, 1044)
SAMPLING = {"temperature": 0.2, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0, "max_tokens": 512}


def read(root, panel, training):
    data = json.loads((root / "panels.json").read_bytes())[panel]
    items = list(map(json.loads, (root / (panel + ".jsonl")).read_bytes().splitlines()))
    if data != {"n": len(items), "sha256": digest(items)}:
        raise ValueError("Input hash mismatch")
    audit(items, panel, training)
    return items


def tasks(root, panels, models, seeds=SEEDS):
    training = training_index()
    for panel in panels:
        items = read(root, panel, training)
        for variant, case, prompt in requests_for(panel, items):
            for seed in seeds:
                for arm, model in models.items():
                    body = {"model": model, "messages": prompt, "seed": seed, **SAMPLING}
                    yield (
                        {
                            "panel": panel,
                            "variant": variant,
                            "id": case["id"],
                            "seed": seed,
                            "arm": arm,
                            "request_sha256": fingerprint(body),
                        },
                        body,
                    )


def headers(url):
    if re.fullmatch(r"https://[0-9a-f]{24}--8000\.hf\.jobs/v1", url):
        return {"Authorization": "Bearer " + os.environ["EEG_HF_JOB_TOKEN"]}
    if urlsplit(url).hostname not in ("localhost", "127.0.0.1") or urlsplit(url).scheme != "http":
        raise ValueError("Use a local or protected HF Jobs endpoint")
    return {}


def generate(job, url, auth):
    key, body = job
    for attempt in range(4):
        try:
            with requests.post(
                url + "/chat/completions", headers=auth, json=body, timeout=(10, 180), allow_redirects=False
            ) as response:
                if response.status_code not in (429, 502, 503, 504):
                    response.raise_for_status()
                    data = response.json()
                    break
        except (requests.Timeout, requests.ConnectionError):
            pass
        time.sleep(2**attempt)
    else:
        raise RuntimeError("Transport failed repeatedly")
    if data["model"] != body["model"] or len(data["choices"]) != 1:
        raise ValueError("Unexpected server response")
    choice = data["choices"][0]
    return key | {
        "text": choice["message"]["content"],
        "finish": choice["finish_reason"],
        "usage": data["usage"],
        "transport_retries": attempt,
    }


def run(root, panels, models, output, url, workers=24, seeds=SEEDS):
    if len(set(models.values())) != len(models) or not models:
        raise ValueError("Missing or repeated model")
    auth = headers(url)
    jobs = list(tasks(root, panels, models, seeds))
    meta = {"models": models, "sampling": SAMPLING, "panels": panels, "seeds": list(seeds), "n": len(jobs)}
    with output.open("x") as stream, ThreadPoolExecutor(workers) as pool:
        stream.write(encode(meta) + "\n")
        for i, answer in enumerate(pool.map(lambda job: generate(job, url, auth), jobs), 1):
            stream.write(encode(answer) + "\n")
            if i % 100 == 0:
                stream.flush()
                sys.stdout.write(f"{i}/{len(jobs)}\n")
                sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--panels", nargs="+", required=True)
    parser.add_argument("--models", type=json.loads, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--workers", type=int, default=24)
    run(**vars(parser.parse_args()))
