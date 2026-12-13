"""Replay the paired EEG study from inside the Halo image against a running vLLM server.

Needs no Docker socket and no Git history: the checkout's evaluator sources are matched by content against the
locked evaluator, and each repetition is scored by node_score with the cohort's own frozen sampling settings.
"""

import argparse
import json
import shlex
import shutil
import sys
import time
from argparse import Namespace
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from huggingface_hub import snapshot_download

from projects.eeg.halo.node_score import run_score, verify_inputs, verify_sealed_run
from projects.eeg.halo.release_eval import EVIDENCE, PROTOCOL_SHA256, RELEASE_FILES, ROOT, hub_revision, summarize
from projects.eeg.halo.repeated_comparison import compare_repeated, verify_repeated_inputs
from projects.eeg.halo.sft_checkpoint import verify_pilot_adapter

COHORT_MOUNT = Path("/pilot")
EVALUATOR_SOURCES = (
    "halo",
    "scripts",
    "projects/__init__.py",
    "projects/eeg/__init__.py",
    "projects/eeg/contracts",
    "projects/eeg/environment",
    "projects/eeg/grading",
    "projects/eeg/halo/evaluate.py",
    "projects/eeg/halo/serving_provenance.py",
    "projects/eeg/halo/sft_checkpoint.py",
)
# Content digests of EVALUATOR_SOURCES that run the locked evaluator's scoring path. A later digest is admitted only
# when its changes leave that path untouched; the reason is recorded beside it.
ACCEPTED_EVALUATOR_SOURCES_SHA256 = {
    "5c1b554aeb23e00565d23c1f5d936d2ce1391c56ea5649d5b0020ad247309e40": "evaluator projection commit 0028d5f3",
    "27654d37167cbd97f64f8a4794adf950ef198f783cfb7b466dc380d2983a8858": (
        "adds the checklist_control environment option and --checklist-control flag, both off by default"
    ),
}


def evaluator_sources_sha256(root: Path) -> str:
    digest = sha256()
    for name in EVALUATOR_SOURCES:
        path = root / name
        files = (
            sorted(p for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
            if path.is_dir()
            else [path]
        )
        for file in files:
            digest.update(f"{file.relative_to(root).as_posix()}\0{sha256(file.read_bytes()).hexdigest()}\n".encode())
    return digest.hexdigest()


def verify_evaluator_sources(root: Path) -> None:
    if evaluator_sources_sha256(root) not in ACCEPTED_EVALUATOR_SOURCES_SHA256:
        raise ValueError("The checkout's evaluator sources differ from the locked evaluator; use the release commit")


def stage(inputs: Path, model: tuple[str, str], evaluation: tuple[str, str]) -> None:
    protocol = (EVIDENCE / "replay-protocol.json").read_bytes()
    if sha256(protocol).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("Release protocol has changed")
    inputs.mkdir(mode=0o700)
    for kind, (repo, revision) in (("model", model), ("dataset", evaluation)):
        snapshot_download(
            repo,
            repo_type=kind,
            revision=revision,
            local_dir=inputs,
            allow_patterns=list(RELEASE_FILES[kind]),
            token=False,
        )
    (inputs / "protocol.json").write_bytes(protocol)


@contextmanager
def mount_cohort(cohort: Path):
    """Provide the native evaluator's fixed /pilot alias without changing the verified bundle path."""
    target = cohort.resolve(strict=True)
    if COHORT_MOUNT.is_symlink() and COHORT_MOUNT.resolve() == target:
        yield COHORT_MOUNT
        return
    COHORT_MOUNT.symlink_to(target, target_is_directory=True)
    try:
        yield COHORT_MOUNT
    finally:
        if COHORT_MOUNT.is_symlink() and COHORT_MOUNT.readlink() == target:
            COHORT_MOUNT.unlink()


@contextmanager
def serving_bundle(source: Path, destination: Path, receipt: str):
    """Match the absolute path in vLLM's model card. Never modify an existing mount."""
    try:
        destination.mkdir(mode=0o700)
    except FileExistsError:
        verify_pilot_adapter(destination, receipt)
        yield destination
    else:
        try:
            # Only copy from a bundle already verified by verify_inputs. Check the copy as well.
            shutil.copytree(source, destination, dirs_exist_ok=True, symlinks=True)
            verify_pilot_adapter(destination, receipt)
            yield destination
        finally:
            shutil.rmtree(destination)


def server_command(plan: dict, adapters: Path) -> list[str]:
    launch = plan["server_argv"]
    separator = launch.index("--")
    image, command = launch[separator - 1], launch[separator + 1 :]
    mounts = [
        arg
        for rep in plan["repetitions"]
        for arg in ("-v", f"{(adapters / rep['bundle']).resolve()}:/adapter-{rep['training_seed']}:ro")
    ]
    return [
        "docker", "run", "--detach", "--name", "eeg-vllm", "--publish", "127.0.0.1:8000:8000", "--gpus", "1", "--ipc", "host",
        "-e", "HF_HUB_DISABLE_IMPLICIT_TOKEN=1", "-e", "VLLM_ALLOW_RUNTIME_LORA_UPDATING=0",
        *mounts, "--entrypoint", command[0], image, *command[1:],
    ]  # fmt: skip


def score(inputs: Path, cohort: Path, plan: dict, server_url: str | None) -> None:
    """Check every repetition's sealed inputs, then score both arms of each when a server URL is given."""
    freeze_path = cohort / "trusted/freeze.json"
    for rep in plan["repetitions"]:
        bundle = inputs / rep["bundle"]
        args = Namespace(
            cohort=COHORT_MOUNT,
            bundle=bundle,
            receipt_sha256=rep["receipt_sha256"],
            evaluator_commit=plan["candidate_commit"],
            protocol=inputs / "protocol.json",
            protocol_sha256=PROTOCOL_SHA256,
            isolation_receipt=inputs / plan["sealed_isolation"]["path"],
            training_inputs=inputs / rep["run_inputs"] / "inputs.json",
            sampling_seed=rep["sampling_seed"],
            base_url=server_url,
            arm="pair",
            output_dir=inputs / rep["archive"],
        )
        freeze, identity, receipt = verify_inputs(cohort, freeze_path, bundle, rep["receipt_sha256"])
        verify_sealed_run(args, freeze, identity, receipt)
        destination = COHORT_MOUNT.parent / f"adapter-{rep['training_seed']}"
        with serving_bundle(bundle, destination, rep["receipt_sha256"]) as args.bundle:
            if server_url is not None:
                args.output_dir.mkdir()
                run_score(args, freeze, identity, receipt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=hub_revision, required=True)
    parser.add_argument("--evaluation", type=hub_revision, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--server-url", help="OpenAI-compatible URL of the vLLM server from --print-server-command")
    mode.add_argument("--print-server-command", action="store_true", help="Stage inputs and print the vLLM launch")
    mode.add_argument("--check-only", action="store_true", help="Stage and verify inputs without inference")
    args = parser.parse_args()
    started = time.monotonic()
    scratch = args.scratch.resolve()
    if scratch.is_relative_to(ROOT):
        parser.error("Scratch must be outside the repository")
    verify_evaluator_sources(ROOT)
    scratch.mkdir(mode=0o700, exist_ok=True)
    inputs = scratch / "inputs"
    if not inputs.exists():
        stage(inputs, args.model, args.evaluation)
    protocol = inputs / "protocol.json"
    if protocol.read_bytes() != (EVIDENCE / "replay-protocol.json").read_bytes():
        raise ValueError("Staged protocol differs from the release protocol; use a new scratch directory")
    plan = json.loads(protocol.read_bytes())
    cohort = inputs / "cohort"
    verify_repeated_inputs(cohort, cohort / "trusted/freeze.json", protocol, PROTOCOL_SHA256)
    if args.print_server_command:
        sys.stdout.write(shlex.join(server_command(plan, inputs)) + "\n")
        return
    with mount_cohort(cohort):
        score(inputs, cohort, plan, args.server_url)
    if args.check_only:
        sys.stdout.write("Input checks passed. No model inference ran.\n")
        return
    report = compare_repeated(cohort, cohort / "trusted/freeze.json", protocol, PROTOCOL_SHA256)
    (scratch / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    summary = summarize(report) | {"elapsed_seconds": time.monotonic() - started, "server_url": args.server_url}
    (scratch / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
