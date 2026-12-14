"""Retrieve the public EEG study by file digest and replay or retrain it on one node."""

import argparse
import json
import shlex
import shutil
import subprocess
import sys
import tarfile
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import mkdtemp
from urllib.request import urlopen

from projects.eeg.halo.release_eval import EVIDENCE, PROTOCOL_SHA256, ROOT
from projects.eeg.halo.replay_sealed_on_node import bind, docker_run
from projects.eeg.transfer_study import replay
from projects.eeg.transfer_study.receipts import CANDIDATE

STUDY = EVIDENCE.parents[1] / "transfer-study"
HUB_ID = "kazumah/halo-eeg-alpha"


def _fetch(name: str, destination: Path, expected: str, local: Path | None, *, dataset: bool = False) -> None:
    prefix = "datasets/" if dataset else ""
    url = f"https://huggingface.co/{prefix}{HUB_ID}/resolve/main/{name}"
    with (local / name).open("rb") if local else urlopen(url, timeout=120) as source, destination.open("xb") as target:
        shutil.copyfileobj(source, target)
    with destination.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"{name} differs from the release. Check the source and use a new output directory.")


def _unpack(kit: Path, local: Path | None, name: str, *, expected: str | None = None) -> None:
    archive = kit / f"{name}.tar.gz"
    if expected is None:
        expected = (STUDY / f"{name}.sha256").read_text().split()[0]
    _fetch(archive.name, archive, expected, local, dataset=True)
    with tarfile.open(archive, "r:gz") as packet:
        for item in packet:
            if (
                (kit / item.name).exists()
                or not item.isfile()
                or item.name.startswith("/")
                or ".." in Path(item.name).parts
            ):
                raise ValueError(f"Unexpected kit entry {item.name}")
            packet.extract(item, kit, filter="data")
    archive.unlink()


def stage(kit: Path, local: Path | None, *, retrain: bool = False) -> None:
    kit.mkdir(mode=0o700)
    _unpack(kit, local, "kit")
    if retrain:
        return
    serving = kit / "candidate/serving"
    adapter = serving / "adapter"
    adapter.mkdir(parents=True)
    receipt = serving / "checkpoint.json"
    _fetch(receipt.name, receipt, CANDIDATE, local)
    for name, expected in json.loads(receipt.read_bytes())["adapter"].items():
        _fetch(name, adapter / name, expected, local)


def _stage_retrained(kit: Path, snapshot: Path) -> str:
    """Copy only the adapter from the judge's own completed seed-42 training run."""
    source = snapshot / "serving"
    raw = (source / "checkpoint.json").read_bytes()
    digest = sha256(raw).hexdigest()
    if json.loads((snapshot / "complete.json").read_bytes()) != {"step": 64, "receipt_sha256": digest}:
        raise ValueError("Expected a completed step-64 training snapshot")
    reference = (STUDY / "checkpoint.json").read_bytes()
    if sha256(reference).hexdigest() != CANDIDATE:
        raise ValueError("Wrong reference receipt")
    expected, record = json.loads(reference), json.loads(raw)
    if any(record[k] != expected[k] for k in ("seed", "step", "base_model", "model_revision")):
        raise ValueError("Retrain the same base model for 64 steps with seed 42")

    # Host training uses fixed /scratch mounts. In-image training emits the two absolute paths instead.
    paths = snapshot.resolve().parent.parent
    config = (STUDY / "training.yaml").read_bytes()
    inputs = (STUDY / "inputs.json").read_bytes()
    if (
        sha256(config).hexdigest() != expected["training_config_sha256"]
        or sha256(inputs).hexdigest() != expected["training_inputs_sha256"]
    ):
        raise ValueError("Reference training documents changed")
    inside = config.replace(b"/scratch/eeg-dataset", str(paths / "inputs/ready/dataset").encode()).replace(
        b"/scratch/eeg-sft/checkpoints", str(paths / "eeg-sft/checkpoints").encode()
    )
    training = (snapshot / "state/training.yaml").read_bytes()
    metadata = (snapshot / "state/inputs.json").read_bytes()
    if (
        training not in (config, inside)
        or sha256(training).hexdigest() != record["training_config_sha256"]
        or sha256(metadata).hexdigest() != record["training_inputs_sha256"]
        or json.loads(metadata) != json.loads(inputs) | {"training_config_sha256": record["training_config_sha256"]}
    ):
        raise ValueError("Retrained snapshot differs from the study recipe or inputs")

    target = kit / "candidate/serving"
    adapter = target / "adapter"
    adapter.mkdir(parents=True)
    if record["adapter"].keys() != expected["adapter"].keys():
        raise ValueError("Unexpected adapter file list")
    for name in expected["adapter"]:
        _fetch(name, adapter / name, record["adapter"][name], source / "adapter")
    lora = json.loads((adapter / "adapter_config.json").read_bytes())
    if (
        lora["base_model_name_or_path"] != expected["base_model"]
        or lora["revision"] != expected["model_revision"]
        or lora["peft_type"] != "LORA"
        or (lora["r"], lora["lora_alpha"]) != (64, 128)
        or sorted(lora["target_modules"])
        != ["down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj"]
    ):
        raise ValueError("Retrained adapter differs from the study configuration")
    (target / "checkpoint.json").write_bytes(raw)
    return digest


def _server(plan: dict, kit: Path, candidate: str = CANDIDATE) -> list[str]:
    return ["docker", "run", "--rm", "-p", "127.0.0.1:8000:8000", *replay.server_args(plan, kit, candidate)]


def _train(image: str, kit: Path, output: Path, seed: int, inside: bool) -> None:
    data = kit / "ready/dataset"
    digest = json.loads((STUDY / "inputs.json").read_bytes())["preflight_sha256"]
    scratch = output if inside else Path("/scratch")
    args = [
        "-m",
        "projects.eeg.halo.sft_worker",
        "--dataset",
        str(data if inside else scratch / "eeg-dataset"),
        "--preflight-sha256",
        digest,
        "--steps",
        "64",
        "--save-every",
        "64",
        "--seed",
        str(seed),
        "--run-dir",
        str(scratch / "eeg-sft"),
        "--durable",
        str(scratch / f"seed-{seed}"),
    ]
    if inside:
        subprocess.run([sys.executable, *args], check=True)
    else:
        docker_run(
            "run",
            "--rm",
            "--gpus",
            "1",
            "--ipc",
            "host",
            *replay.worker_args(),
            *bind(ROOT, "/work"),
            "-w",
            "/work",
            "-e",
            "PYTHONPATH=/work",
            "-e",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN=1",
            *bind(output, "/scratch", readonly=False),
            *bind(data, "/scratch/eeg-dataset", readonly=False),
            "--entrypoint",
            "python",
            image,
            *args,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    destinations = parser.add_mutually_exclusive_group(required=True)
    destinations.add_argument("--output", type=Path, help="New directory outside this checkout")
    destinations.add_argument(
        "--output-parent", type=Path, help="Create a unique output under this existing directory"
    )
    parser.add_argument("--retrained", type=Path, help="Score your own completed seed-42/step-64 snapshot")
    parser.add_argument("--local-dir", type=Path, help="Use already downloaded Hub files")
    panel_args = parser.add_mutually_exclusive_group()
    panel_args.add_argument("--panel", choices=(*replay.PANELS, "blind", "lemon"), default="synthetic")
    panel_args.add_argument("--fresh-seed", type=int, help="Generate 24 new paired recordings for checklist scoring")
    parser.add_argument("--inside", action="store_true", help="Run within Halo, without Docker")
    parser.add_argument("--seed", type=int, default=42, help="Training seed, only for --retrain")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--audit", action="store_true", help="Regrade archived trajectories without inference")
    modes.add_argument("--check-only", action="store_true", help="Check inputs without inference")
    modes.add_argument("--retrain", action="store_true")
    modes.add_argument(
        "--print-server-command", action="store_true", help="Stage and print the host launch for --inside"
    )
    args = parser.parse_args()
    if args.fresh_seed is not None and (args.retrain or args.audit or args.print_server_command):
        parser.error("--fresh-seed requires live scoring or --check-only")
    if args.retrained and (args.audit or args.retrain):
        parser.error("--retrained requires new scoring, server preparation or --check-only")
    output = (args.output or args.output_parent).resolve()
    if output.is_relative_to(ROOT):
        parser.error("Use a fresh output directory outside the repository")
    if (not args.retrain and args.seed != 42) or args.seed < 0:
        parser.error("Use --seed only with --retrain and a nonnegative seed")
    protocol = (EVIDENCE / "replay-protocol.json").read_bytes()
    if sha256(protocol).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("Unexpected replay protocol")
    plan = json.loads(protocol)
    if args.output_parent:
        output = Path(mkdtemp(prefix="eeg-", dir=output))
        sys.stderr.write(f"EEG output directory: {output}\n")
    else:
        output.mkdir(mode=0o700)
    kit = output / "inputs"
    stage(kit, args.local_dir, retrain=args.retrain or args.retrained is not None)
    candidate = _stage_retrained(kit, args.retrained) if args.retrained else CANDIDATE
    if args.panel == "blind" and not args.retrain:
        _unpack(kit, args.local_dir, "wording")
    if args.panel == "lemon" and not args.retrain:
        _unpack(kit, args.local_dir, "lemon")
    if args.retrain:
        _train(plan["evaluator_image"], kit, output, args.seed, args.inside)
        return
    if args.print_server_command:
        sys.stdout.write(shlex.join(_server(plan, kit, candidate)) + "\n")
        return

    mode = "audit" if args.audit else "check" if args.check_only else "run"
    results = output / "results"
    panel = args.panel
    if args.fresh_seed is not None:
        panel = "blind"
        fresh = ["-m", "projects.eeg.transfer_study.judge_fresh", str(kit), str(args.fresh_seed)]
        if args.inside:
            subprocess.run([sys.executable, *fresh], check=True)
        else:
            docker_run(
                "run",
                "--rm",
                "--platform",
                "linux/amd64",
                "--network",
                "none",
                *replay.worker_args(),
                *bind(ROOT, "/work"),
                "-w",
                "/work",
                "-e",
                "PYTHONPATH=/work",
                "-e",
                "GIT_CONFIG_COUNT=1",
                "-e",
                "GIT_CONFIG_KEY_0=safe.directory",
                "-e",
                "GIT_CONFIG_VALUE_0=/work",
                *bind(kit, str(kit), readonly=False),
                "--entrypoint",
                "python",
                plan["evaluator_image"],
                *fresh,
            )
    if args.inside:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "projects.eeg.transfer_study.judge_image",
                str(kit),
                mode,
                str(results),
                panel,
                candidate,
            ],
            check=True,
        )
    else:
        replay.run(kit, mode, results, [panel], candidate=candidate)
    if mode == "check":
        sys.stdout.write("Inputs verified. No inference ran.\n")
        return
    rows = json.loads((results / f"{panel}.json").read_bytes())["results"]
    summary = {"mode": mode, "panel": panel, "models": {}}
    if args.retrained:
        summary["retrained_receipt_sha256"] = candidate
    if args.fresh_seed is not None:
        summary["fresh_seed"] = args.fresh_seed
    for model in ("base", "original", "candidate"):
        row = rows[model + "_checklist"]
        summary["models"][model] = {
            "trials": len(row["trials"]),
            "native": row["pairs"]["native"],
            "first_json_or_direct": row["pairs"]["verbatim_direct"],
        }
    encoded = json.dumps(summary, indent=2) + "\n"
    (output / "summary.json").write_text(encoded)
    sys.stdout.write(encoded)


if __name__ == "__main__":
    main()
