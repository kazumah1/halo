"""Rebuild the fresh pairs, score a fixed adapter, and independently analyze the archives."""

import argparse
import json
import subprocess
import sys
import time
import uuid
from hashlib import sha256
from pathlib import Path

from projects.eeg.halo.release_eval import EVIDENCE, PROTOCOL_SHA256, ROOT
from projects.eeg.halo.replay_sealed_on_node import bind, docker_run, query_gpus, wait_for_server

ORIGINAL_SEED = 20261213
EXPORT_SHA256 = "212b21b62b9bf921d2d00bb15c70538893855868647ca5fc90112ccdc2140321"

BUILD = """
import sys
from hashlib import sha256
from pathlib import Path
from projects.eeg.data.alpha_transfer import build_development
from projects.eeg.halo.freeze import freeze_development
from projects.eeg.halo.bundle import build_pilot_bundle
data, frozen, pilot = (Path('/results') / name for name in ('data', 'frozen', 'pilot'))
build_development(sha256(('halo-eeg-fresh-fixed-v1:' + sys.argv[1]).encode()).digest(), data, per_type=8, against=[])
freeze_development(data, frozen, minimum_cases=40, contract_version='v4')
build_pilot_bundle(data, frozen, pilot)
"""


def check_inputs(scratch: Path, expected: dict) -> None:
    # The freeze also contains the source revision. Check actual stimulus and verifier bytes across commits.
    for filename, digest in (
        ("frozen/development.jsonl", expected["identity"]["dataset_sha256"]),
        ("data/trusted/pairs.json", expected["pairs_sha256"]),
    ):
        if sha256((scratch / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Regenerated {filename} differs from the recorded inputs")


def check_overlap(scratch: Path) -> dict[str, int]:
    """Compare all generated requests to the frozen 40-row export without mounting any training data."""
    raw = (EVIDENCE / "export-hashes.json").read_bytes()
    if sha256(raw).hexdigest() != EXPORT_SHA256:
        raise ValueError("Training exclusion index changed")
    index = json.loads(raw)
    seen = {name: set() for name in index}
    for line in (scratch / "frozen/development.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        task = row["task_id"]
        record = json.loads((scratch / "data/private/provenance" / f"{task}.json").read_bytes())
        values = {
            "task_id": task,
            "lineage_id": record["case_spec"]["lineage_id"],
            "seed": record["case_spec"]["seed"],
            "input_digest": record["input_digest"],
            "signal_fingerprint": record["signal_fingerprint"],
            "normalized_goal": " ".join(row["prompt"].lower().split()),
        }
        for name, value in values.items():
            seen[name].add(sha256(str(value).encode()).hexdigest())
    return {name: len(values.intersection(index[name])) for name, values in seen.items()}


def run(
    model: Path, scratch: Path, check_only: bool, fresh_seed: int | None = None, cross_prompts: bool = False
) -> None:
    if cross_prompts and fresh_seed is None:
        raise ValueError("The four-arm study requires a fresh seed")
    if fresh_seed == ORIGINAL_SEED:
        raise ValueError("Omit --fresh-seed for the verified replay")
    start = time.monotonic()
    raw = (EVIDENCE / "replay-protocol.json").read_bytes()
    if sha256(raw).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("Release protocol has changed")
    plan = json.loads(raw)
    if scratch.is_relative_to(ROOT) or scratch.is_relative_to(model):
        raise ValueError("Use a new scratch path outside the checkout and model directory")
    scratch.mkdir(mode=0o700)
    base = [
        "run",
        "--rm",
        "--platform",
        "linux/amd64",
        *bind(ROOT, "/work"),
        "-w",
        "/work",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        *bind(scratch, "/results", readonly=False),
    ]
    python = ["--entrypoint", "python", plan["evaluator_image"], "-B"]
    docker_run(
        *base,
        "--network",
        "none",
        "-e",
        "GIT_CONFIG_COUNT=1",
        "-e",
        "GIT_CONFIG_KEY_0=safe.directory",
        "-e",
        "GIT_CONFIG_VALUE_0=/work",
        *python,
        "-c",
        BUILD,
        str(ORIGINAL_SEED if fresh_seed is None else fresh_seed),
    )
    if fresh_seed is None:
        check_inputs(scratch, json.loads((EVIDENCE / "fixed-isolation.json").read_bytes()))
    design = {"fresh_seed": fresh_seed, "shared_with_export": check_overlap(scratch)}
    (scratch / "design.json").write_text(json.dumps(design, indent=2) + "\n")
    sys.stdout.write(json.dumps(design) + "\n")
    if any(design["shared_with_export"].values()):
        raise ValueError("Generated cohort overlaps training. Preserve the overlap report and stop before inference.")
    mounts = []
    for rep in plan["repetitions"]:
        directory = (model / rep["bundle"]).resolve(strict=True)
        if (
            not directory.is_relative_to(model)
            or sha256((directory / "checkpoint.json").read_bytes()).hexdigest() != rep["receipt_sha256"]
        ):
            raise ValueError("Unexpected adapter receipt")
        mounts += bind(directory, f"/adapter-{rep['training_seed']}")
    base += [*bind(scratch / "pilot", "/pilot"), *mounts]
    inputs = [
        "--cohort",
        "/pilot",
        "--freeze",
        "/results/frozen/freeze.json",
        "--pairs",
        "/results/data/trusted/pairs.json",
        "--bundle",
        "/adapter-42",
        *(["--cross-prompts"] if cross_prompts else []),
    ]
    evaluator = [*python, "-m", "projects.eeg.halo.fixed_adapter", *inputs]
    docker_run(*base, "--network", "none", *evaluator, "--check-only")
    if check_only:
        return
    network = "eeg-fixed-" + uuid.uuid4().hex[:12]
    server = network + "-server"
    image, _, executable, *command = plan["server_argv"]
    docker_run("network", "create", network)
    try:
        docker_run(
            "run",
            "--detach",
            "--name",
            server,
            "--network",
            network,
            "--gpus",
            "1",
            "--ipc",
            "host",
            "-e",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN=1",
            "-e",
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING=0",
            *mounts,
            "--entrypoint",
            executable,
            image,
            *command,
        )
        wait_for_server(server)
        gpus = query_gpus(server)
        docker_run(
            *base,
            "--network",
            network,
            *evaluator,
            "--base-url",
            f"http://{server}:8000/v1",
            "--output",
            "/results/archives",
        )
    finally:
        subprocess.run(["docker", "rm", "-f", server], check=False)
        docker_run("network", "rm", network)
    report = json.loads(
        docker_run(
            *base,
            "--network",
            "none",
            *python,
            "-m",
            "projects.eeg.halo.fixed_report",
            *inputs,
            "--archives",
            "/results/archives",
            capture=True,
        )
    )
    report["design"] = design
    (scratch / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(
        json.dumps(
            {
                "gpus": gpus,
                "elapsed_seconds": time.monotonic() - start,
                "pair_success": report["comparison"]["comparisons"]["trained"]["success"],
                "counts": report["clients"]["counts"],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Root of the downloaded three-adapter snapshot")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="Regenerate and verify without allocating a GPU")
    parser.add_argument("--fresh-seed", type=int, help="Generate a separate replication on new synthetic pairs")
    parser.add_argument("--cross-prompts", action="store_true", help="Also run the adapter with the locked checklist")
    args = parser.parse_args()
    run(args.model.resolve(strict=True), args.scratch.resolve(), args.check_only, args.fresh_seed, args.cross_prompts)
