"""Additional untuned and five-shot controls. No model selection. Score offline only."""

import argparse
import json
import sys
from pathlib import Path

from projects.eeg.lab import ministral_confirm, program_run, task, unified_fit, unified_panel

ARMS = ("base", "base_demo")
LOCK = Path(__file__).with_name("unified_controls_lock.json")


def requests(arm):
    if arm not in ARMS:
        raise ValueError("Expected an untuned model")
    demos = {}
    if arm == "base_demo":
        for split, spec, chat in unified_fit.examples():
            if split == "train" and spec["report"] != "other":
                demos.setdefault(spec["report"], chat)
        if set(demos) != {"person", *unified_panel.STAT}:
            raise ValueError("Missing demonstrations")
    prefix = [message for chat in demos.values() for message in chat]
    jobs = []
    for key, raw in unified_panel.requests():
        body = raw | {"messages": prefix + raw["messages"]}
        jobs.append((program_run.key(key, arm, key["repetition"], body) | {"group": "sql"}, body))
    return jobs


def freeze():
    return {arm: task.fingerprint(requests(arm)) for arm in ARMS}


def generate(arm, path, serving):
    # The shared generator always verifies a checkpoint first. Both requested arms finish
    # on the unmodified base before it attaches that adapter for the empty "varied" arm.
    jobs = requests(arm)
    if any(key["arm"] not in ARMS for key, _ in jobs):
        raise ValueError("Expected base requests only")
    digest = json.loads((serving / "checkpoint.json").read_bytes())["adapter"]["adapter_model.safetensors"]
    ministral_confirm.generate(serving / "adapter", path, requests=jobs, retrained_sha256=digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "score"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--serving", type=Path)
    args = parser.parse_args()
    if unified_panel.freeze() != json.loads(unified_panel.LOCK.read_bytes()) or freeze() != json.loads(
        LOCK.read_bytes()
    ):
        raise ValueError("Control inputs changed")
    if args.action == "generate":
        if not args.arm or not args.serving:
            parser.error("Generation needs --arm and --serving")
        generate(args.arm, args.root / f"{args.arm}.jsonl", args.serving)
    else:
        results = {k: unified_panel.score(args.root / f"{k}.jsonl", expected=requests(k)) for k in ARMS}
        sys.stdout.write(task.encode(results) + "\n")
