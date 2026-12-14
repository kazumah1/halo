"""Generate and score the earlier development panels using the same settings and references."""

import argparse
import gc
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from projects.eeg.lab import (
    ministral_confirm,
    paired_context,
    paired_joint,
    paired_language,
    paired_score,
    paired_study,
    paired_syntax,
    program_run,
    program_score,
    task,
)


def panels():
    paired_study.locked()
    studies = {"joint": paired_joint, "language": paired_language, "syntax": paired_syntax, "context": paired_context}
    for study in studies.values():
        if study.freeze() != json.loads(study.LOCK.read_bytes()):
            raise ValueError("Previous study changed")
    return {"primary": paired_study.requests()} | {k: v.requests() for k, v in studies.items()}


def generate(serving, root, panel):
    sha = json.loads((serving / "checkpoint.json").read_bytes())["adapter"]["adapter_model.safetensors"]
    for name, jobs in panels().items():
        if (panel == "primary") == (name == "primary"):
            ministral_confirm.generate(
                serving / "adapter", root / f"{name}.jsonl", requests=jobs, retrained_sha256=sha
            )
            gc.collect()


def blocks(path, name, jobs):
    groups = defaultdict(list)
    for row in program_run.verify(path, jobs):
        parts = row["id"].split("-")
        i = int(parts[0])
        sql = program_score._strip(row["text"])
        if row["finish"] != "stop":
            status = "length"
        elif name == "context":
            status = paired_context.classify(i, sql)
        elif name == "joint":
            status = paired_joint.classify(i, parts[1], parts[2], sql)
        elif name == "syntax":
            status = paired_syntax._grade(i, parts[1], parts[2], sql)
        else:
            raise ValueError("Unknown diagnostic")
        report = parts[1] if name == "syntax" else name
        groups[i, row["repetition"], report].append(status)
    counts = Counter()
    size = 8 if name == "joint" else 4
    for group in groups.values():
        if len(group) != size:
            raise ValueError("Incomplete block")
        counts.update(group)
        counts.update(blocks=1, complete=int(group == ["ok"] * size))
    return counts


def score(root):
    jobs = panels()
    graded = paired_score.grade(root / "primary.jsonl")
    return {
        "primary": paired_score._rates(graded["outcomes"]["varied"], 3)[0],
        "language": paired_language.score(root / "language.jsonl")["arms"]["varied"],
        **{k: blocks(root / f"{k}.jsonl", k, jobs[k]) for k in ("syntax", "joint", "context")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "score"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--panel", choices=("primary", "stress"))
    parser.add_argument("--serving", type=Path)
    args = parser.parse_args()
    if args.action == "generate":
        if not args.panel or not args.serving:
            parser.error("Generation needs --panel and --serving")
        generate(args.serving, args.root, args.panel)
    else:
        sys.stdout.write(task.encode(score(args.root)) + "\n")
