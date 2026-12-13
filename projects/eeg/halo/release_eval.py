"""Fetch pinned public inputs, replay the paired EEG study and print both completion metrics."""

import argparse
import json
import re
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path

from projects.eeg.halo.replay_sealed_on_node import bind, docker_run
from projects.eeg.halo.verify_sealed_replay import verify

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "agent-docs/eeg/release/evidence"
PROTOCOL_SHA256 = "f4a96fac21b0a2cebb72dce3be2ad0a67dc238fe97111cb5a7a3563873a5e8ac"
PROJECTION = "0028d5f3e984251329fb0b8bae5ad82a0ded340a"
RELEASE_FILES = {
    "model": ("seed-*/serving/*", "seed-*/state/inputs.json", "seed-*/state/training.yaml"),
    "dataset": ("cohort/*", "isolation.json"),
}


def hub_revision(value: str) -> tuple[str, str]:
    repo, _, revision = value.partition("@")
    if not re.fullmatch(r"[\w][\w.-]*/[\w][\w.-]*", repo) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise argparse.ArgumentTypeError("Use owner/repo@full-commit-sha")
    return repo, revision


def stage(inputs: Path, model: tuple[str, str], evaluation: tuple[str, str]) -> None:
    protocol = (EVIDENCE / "replay-protocol.json").read_bytes()
    if sha256(protocol).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("Release protocol has changed")
    image = json.loads(protocol)["evaluator_image"]
    inputs.mkdir(mode=0o700)
    for kind, (repo, revision) in (("model", model), ("dataset", evaluation)):
        docker_run(
            "run",
            "--rm",
            "--platform",
            "linux/amd64",
            "-e",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN=1",
            "-e",
            "HF_HUB_DISABLE_TELEMETRY=1",
            *bind(inputs, "/inputs", readonly=False),
            "--entrypoint",
            "hf",
            image,
            "download",
            repo,
            "--repo-type",
            kind,
            "--revision",
            revision,
            "--local-dir",
            "/inputs",
            *(arg for pattern in RELEASE_FILES[kind] for arg in ("--include", pattern)),
        )
    (inputs / "protocol.json").write_bytes(protocol)


def summarize(report: dict) -> dict:
    metrics = ("success", "success_without_nudge")
    arms = ("base", "trained")
    rows = [
        {
            "training_seed": rep["training_seed"],
            "sampling_seed": rep["sampling_seed"],
            **{arm: {key: rep["all"][arm][key] for key in metrics} for arm in arms},
        }
        for rep in report["repetitions"]
    ]
    pooled = {arm: {} for arm in arms}
    for arm in arms:
        for key in metrics:
            count = sum(row[arm][key]["count"] for row in rows)
            total = sum(row[arm][key]["of"] for row in rows)
            pooled[arm][key] = {"count": count, "of": total, "rate": count / total}
    return {"paired_repetitions": rows, "pooled": pooled}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=hub_revision)
    parser.add_argument("--evaluation", type=hub_revision)
    parser.add_argument("--inputs", type=Path, help="Already staged protocol and checkpoint directory")
    parser.add_argument("--cohort", type=Path, help="Already staged portable evaluation directory")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    scratch = args.scratch.resolve()
    if scratch.is_relative_to(ROOT):
        parser.error("Scratch must be outside the repository")
    if args.model and args.evaluation and not (args.inputs or args.cohort):
        scratch.mkdir(mode=0o700)
        inputs = scratch / "inputs"
        stage(inputs, args.model, args.evaluation)
        cohort = inputs / "cohort"
    elif args.inputs and args.cohort and not (args.model or args.evaluation):
        inputs, cohort = args.inputs.resolve(strict=True), args.cohort.resolve(strict=True)
        if scratch.is_relative_to(inputs) or scratch.is_relative_to(cohort):
            parser.error("Keep scratch outside staged inputs")
        scratch.mkdir(mode=0o700)
    else:
        parser.error("Provide --model and --evaluation, or --inputs and --cohort")
    protocol = inputs / "protocol.json"
    result = scratch / "replay"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "projects/eeg/halo/replay_sealed_on_node.py"),
            "--cohort",
            str(cohort),
            "--freeze",
            str(cohort / "trusted/freeze.json"),
            "--protocol",
            str(protocol),
            "--protocol-sha256",
            PROTOCOL_SHA256,
            "--evaluator-projection",
            PROJECTION,
            "--scratch",
            str(result),
            *(["--check-only"] if args.check_only else []),
        ],
        check=True,
    )
    if args.check_only:
        sys.stdout.write("Input checks passed. No model inference ran.\n")
        return
    audit = verify(EVIDENCE / "sealed-aggregate.json", protocol, result)
    (scratch / "comparison.json").write_text(json.dumps(audit, indent=2) + "\n")
    summary = summarize(json.loads((result / "report.json").read_bytes()))
    summary.update(classification=audit["classification"], elapsed_seconds=time.monotonic() - started)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
