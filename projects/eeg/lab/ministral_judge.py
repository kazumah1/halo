"""Run the paired Ministral evaluation on one Linux Docker host with an H200, or regrade saved responses."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from urllib.request import urlopen

from projects.eeg.halo.replay_sealed_on_node import bind, docker_run

ROOT = Path(__file__).resolve().parents[3]
LOCK = ROOT / "agent-docs/eeg/transfer-study/confirm-lock.json"
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
SOURCE = "https://huggingface.co/kazumah/halo-eeg-ministral/resolve/main"
WORKER = ("--entrypoint", "python", IMAGE, "-m", "projects.eeg.lab.ministral_confirm")


REFERENCE = ROOT / "agent-docs/eeg/ministral/checkpoint.json"


def _retrained(root: Path) -> str:
    """Check consistency of a locally produced fit, without expecting deterministic training bytes."""
    raw = (root / "serving/checkpoint.json").read_bytes()
    if json.loads((root / "complete.json").read_bytes()) != {"step": 256, "receipt_sha256": sha256(raw).hexdigest()}:
        raise ValueError("Incomplete training receipt")
    receipt = json.loads(raw)
    expected = json.loads(REFERENCE.read_bytes())
    trainer = (root / "state/trainer_state.json").read_bytes()
    if json.loads(trainer)["global_step"] != 256:
        raise ValueError("Wrong trainer step")
    expected["trainer_state_sha256"] = sha256(trainer).hexdigest()
    weights = receipt["adapter"]["adapter_model.safetensors"]
    expected["adapter"]["adapter_model.safetensors"] = weights
    if receipt != expected:
        raise ValueError("Retrain does not match the frozen recipe")
    return weights


def _stage(adapter: Path, local: Path | None, retrained: str | None = None) -> None:
    # The in-image worker checks these lock entries against its own constants before loading the adapter.
    lock = json.loads(LOCK.read_bytes())
    if retrained is not None:
        lock["weights"] = retrained
    for name, key in (("adapter_config.json", "config"), ("adapter_model.safetensors", "weights")):
        path = adapter / name
        with (
            (local / name).open("rb") if local else urlopen(f"{SOURCE}/{name}", timeout=120) as src,
            path.open("xb") as dst,
        ):
            shutil.copyfileobj(src, dst)
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != lock[key]:
                raise ValueError(f"SHA-256 mismatch for {name}. Use the frozen step-256 adapter.")


def _generate(common: list[str], output: Path, local: Path | None, fit: Path | None) -> Path:
    with TemporaryDirectory() as tmp:
        adapter = Path(tmp)
        digest = _retrained(fit) if fit else None
        _stage(adapter, fit / "serving/adapter" if fit else local, digest)
        if fit:
            shutil.copyfile(fit / "serving/checkpoint.json", output / "retrained.json")
            sys.stdout.write(f"Retraining comparison, weights SHA-256 {digest}\n")
        docker_run(
            *common,
            "--gpus",
            "1",
            "-e",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN=1",
            "-e",
            "HF_HUB_DISABLE_TELEMETRY=1",
            "-e",
            "HF_HOME=/tmp/hf",
            "-e",
            "PYTHONUNBUFFERED=1",
            *bind(adapter, "/adapter"),
            *bind(output, "/out", readonly=False),
            *WORKER,
            "generate",
            "/out/answers.jsonl",
            "--adapter",
            "/adapter",
            *(["--retrained-sha256", digest] if fit else []),
        )
    return output / "answers.jsonl"


def _score(common: list[str], answers: Path, *, hosted: bool = False) -> str:
    if not answers.is_file():
        raise ValueError(f"Expected a JSONL file at {answers}")
    # Keep any first-time image download separate from the scorer's JSON stream.
    if subprocess.run(
        ["docker", "image", "inspect", IMAGE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ).returncode:
        docker_run("pull", "--platform", "linux/amd64", IMAGE)
    return docker_run(
        *common,
        "--pull=never",
        "--network",
        "none",
        "--memory",
        "1850m",
        "--pids-limit",
        "80",
        "--cpus",
        "2",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,noexec,size=64m",
        "-e",
        "NVIDIA_VISIBLE_DEVICES=void",
        "-e",
        "OMP_NUM_THREADS=1",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        *bind(answers.resolve(), "/answers.jsonl"),
        *(
            ("--entrypoint", "python", IMAGE, "-m", "projects.eeg.lab.ministral_hosted")
            if hosted
            else (*WORKER, "score")
        ),
        "/answers.jsonl",
        capture=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--retrained", type=Path, help="Compare a trusted local seed-42 output from ministral_retrain")
    source.add_argument("--local-adapter", type=Path, help="Verify local adapter files and download the public base")
    source.add_argument(
        "--answers", type=Path, help="Regrade JSONL without a GPU or models. Cache the image for offline use."
    )
    source.add_argument("--hosted-answers", type=Path, help="Only regrade the separate synthetic OpenRouter controls")
    args = parser.parse_args(argv)
    common = [
        "run",
        "--rm",
        "--platform",
        "linux/amd64",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "HOME=/tmp",
        "-e",
        "USER=halo",
        "-e",
        "TORCHINDUCTOR_CACHE_DIR=/tmp/inductor",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "PYTHONPATH=/work",
        "-w",
        "/work",
        *bind(ROOT / "projects/eeg", "/work/projects/eeg"),
        *bind(LOCK, f"/work/{LOCK.relative_to(ROOT)}"),
    ]
    if args.hosted_answers:
        inputs = LOCK.with_name("hosted-confirm-lock.json")
        common.extend(bind(inputs, f"/work/{inputs.relative_to(ROOT)}"))
        sys.stdout.write(_score(common, args.hosted_answers, hosted=True))
        return
    output = Path(mkdtemp(prefix="ministral-", dir="/tmp"))
    sys.stdout.write(f"Results directory: {output}\n")
    sys.stdout.flush()
    answers = args.answers or _generate(common, output, args.local_adapter, args.retrained)
    raw = _score(common, answers)
    report = json.loads(raw)
    path = output / "report.json"
    with path.open("x") as stream:
        stream.write(raw)
    for arm, scores in report["arms"].items():
        sys.stdout.write(
            f"{arm}: {scores['complete']}/{scores['pairs']} complete pairs, "
            f"{scores['solve']}/{scores['requests']} requests solved\n"
        )
    for arm, groups in report["general"].items():
        correct = sum(group["correct"] for group in groups.values())
        total = sum(group["total"] for group in groups.values())
        sys.stdout.write(f"{arm}: {correct}/{total} general probes correct\n")
    sys.stdout.write(f"Full report: {path}\n")


if __name__ == "__main__":
    main()
