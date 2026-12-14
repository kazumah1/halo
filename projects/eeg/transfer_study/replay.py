"""Recheck, regrade offline, or rerun the development-only transfer experiment."""

import argparse
import json
import os
import subprocess
import sys
import uuid
from hashlib import sha256
from pathlib import Path

from projects.eeg.halo.release_eval import EVIDENCE, PROTOCOL_SHA256, ROOT
from projects.eeg.halo.replay_sealed_on_node import bind, docker_run, wait_for_server
from projects.eeg.transfer_study.receipts import CANDIDATE, ORIGINAL

PANELS = ("synthetic", "real", "filtered", "balanced")


def worker_args() -> list[str]:
    # Fresh cohorts and checkpoints use 0700. Keep their owner consistent across the host and workers.
    return [
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "HOME=/tmp",
        "-e",
        "USER=halo",
        "-e",
        "HF_HOME=/tmp/hf",
        "-e",
        "TORCHINDUCTOR_CACHE_DIR=/tmp/inductor",
    ]


def verify_panel(root, spec):
    files = {
        "pairs": ("data/trusted/pairs.json", spec["pairs_sha256"]),
        "freeze": ("frozen/freeze.json", spec["identity"]["freeze_sha256"]),
        "tasks": ("pilot/trusted/development.jsonl", spec["identity"]["dataset_sha256"]),
    }
    for name, (path, expected) in files.items():
        if sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{root.name} {name} do not match the study")


def panel_spec(root):
    if root.name in ("blind", "lemon"):
        return json.loads((root / "isolation.json").read_bytes())
    return json.loads((EVIDENCE.parents[1] / "transfer-study/isolation.json").read_bytes())[root.name]


def adapter_mounts(kit, candidate=CANDIDATE):
    mounts, aliases = [], []
    for label, receipt in (("original", ORIGINAL), ("candidate", candidate)):
        target = f"/locked/{label}/serving"
        mounts += bind(kit / label / "serving", target)
        aliases.append(f"eeg-sft-{receipt}={target}/adapter")
    return mounts, aliases


def server_args(plan, kit, candidate=CANDIDATE):
    mounts, aliases = adapter_mounts(kit, candidate)
    image, _, executable, *args = plan["server_argv"]
    args = args[: args.index("--lora-modules") + 1] + aliases
    return [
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
        *args,
    ]


def run(kit, mode, output, panels=PANELS, *, candidate=CANDIDATE):
    raw = (EVIDENCE / "replay-protocol.json").read_bytes()
    if sha256(raw).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("Protocol has changed")
    plan = json.loads(raw)
    mounts, _ = adapter_mounts(kit, candidate)
    common = [
        "run",
        "--rm",
        "--platform",
        "linux/amd64",
        *worker_args(),
        *bind(ROOT, "/work"),
        "-w",
        "/work",
        "-e",
        "PYTHONPATH=/work",
    ]
    python = ["--entrypoint", "python", plan["evaluator_image"], "-B", "-m"]
    measure = {}
    for panel in panels:
        root = kit / "cohorts" / panel
        verify_panel(root, panel_spec(root))
        measure[panel] = [
            *mounts,
            *bind(root / "pilot", "/pilot"),
            *bind(root / "frozen/freeze.json", "/freeze.json"),
            *python,
            "projects.eeg.transfer_study.measure",
            "--panel",
            panel,
            "--original",
            ORIGINAL,
            "--candidate",
            candidate,
        ]
        if mode != "audit":
            docker_run(*common, "--network", "none", *measure[panel])
    if mode == "check":
        return
    output.mkdir(mode=0o700)
    archives = (kit if mode == "audit" else output) / "archives"
    if mode == "run":
        server = "plan-" + uuid.uuid4().hex
        archives.mkdir()
        docker_run("run", "--detach", "--name", server, *server_args(plan, kit, candidate))
        try:
            wait_for_server(server)
            for panel in panels:
                (archives / panel).mkdir()
                docker_run(
                    *common,
                    "--network",
                    "container:" + server,
                    *bind(archives / panel, "/results", readonly=False),
                    *measure[panel],
                    "--url",
                    "http://127.0.0.1:8000/v1",
                )
        finally:
            subprocess.run(["docker", "rm", "-f", server], check=True)
    for panel in panels:
        docker_run(
            *common,
            "--network",
            "none",
            *bind(kit / "cohorts" / panel, "/" + panel),
            *bind((archives / panel).resolve(strict=True), "/archives"),
            *bind(output, "/out", readonly=False),
            *python,
            "projects.eeg.transfer_study.report",
            "/" + panel,
            "/archives",
            f"/out/{panel}.json",
            "--candidate-receipt",
            candidate,
        )
        scores = json.loads((output / f"{panel}.json").read_bytes())["results"]
        for name, row in scores.items():
            counts = row["pairs"]
            sys.stdout.write(
                f"{panel} {name} ({len(row['trials'])} trials)  native {counts['native']}, first JSON or direct {counts['verbatim_direct']}, correct plan {counts['correct_plan_committed']}\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "audit", "run"])
    parser.add_argument("kit", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--panel", choices=PANELS, help="Default is all four panels")
    args = parser.parse_args()
    if args.mode != "check" and args.output is None:
        parser.error("Supply a new output directory")
    run(
        args.kit.resolve(strict=True),
        args.mode,
        args.output.resolve() if args.output else None,
        [args.panel] if args.panel else PANELS,
    )
