"""Run one paired three-seed comparison on a Linux Docker host, or regrade its text offline."""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
from contextlib import contextmanager
from hashlib import file_digest
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory, mkdtemp
from urllib.request import urlopen

from projects.eeg.halo.replay_sealed_on_node import bind, docker_run
from projects.eeg.lab.ministral_judge import IMAGE, ROOT
from projects.eeg.lab.ministral_retrain import FILES, HUB

SOURCE = "https://huggingface.co/kazumah/halo-eeg-unified/resolve/main"
RECEIPT = "29f06570b0ed397eed55eb142a794058087632ef11fb5b151a724d2f541ad1ab"
PREFLIGHT = "203a655d5e3e1471729a8fd265e842969bbef21ff67509dff3217fd2b5a4e672"
WEIGHTS = "bbfc97cd29ee6b5527f56dadaac1a3d68ee49ae7c3bda116f7e994b28227b9c6"
WORKER = ("--entrypoint", "python", IMAGE, "-m", "projects.eeg.lab.unified_judge")
ARMS = ("base", "train42")


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _weights(folder, retrained):
    receipt = folder / "checkpoint.json"
    if not retrained:
        if _digest(receipt) != RECEIPT:
            raise ValueError("Expected the published seed-42 checkpoint")
        return WEIGHTS
    state = folder.parent / "state"
    config = ROOT / "examples/sft/ministral3/ministral-3b-eeg-unified-42.yaml"
    trainer = state / "trainer_state.json"
    spec = json.loads(receipt.read_bytes())
    if (
        json.loads((folder.parent / "complete.json").read_bytes()) != {"step": 768, "receipt_sha256": _digest(receipt)}
        or spec["seed"] != 42
        or spec["step"] != 768
        or spec["preflight_sha256"] != PREFLIGHT
        or _digest(state / "preflight.json") != PREFLIGHT
        or spec["training_config_sha256"] != _digest(config)
        or spec["trainer_state_sha256"] != _digest(trainer)
        or json.loads(trainer.read_bytes())["global_step"] != 768
    ):
        raise ValueError("Incomplete or inconsistent seed-42 retrain")
    return spec["adapter"]["adapter_model.safetensors"]


def _rename(rows, seed):
    """Remix existing clause pairs and generate new labels. The table values and settings stay fixed."""
    rng = Random(seed)
    forms = list(rows)
    rng.shuffle(forms)
    names = iter(rng.sample(range(10000, 100000), 2 * len(rows)))
    for row, form in zip(rows, forms, strict=True):
        a, b = f"Cue {next(names)}", f"Cue {next(names)}"
        phrases = {k: form[k].replace(form["first"], a).replace(form["second"], b) for k in ("forward", "backward")}
        yield row | {"first": a, "second": b, **phrases}


@contextmanager
def _panel(seed):
    from projects.eeg.lab import unified_controls, unified_panel  # noqa: PLC0415

    if unified_panel.freeze() != json.loads(unified_panel.LOCK.read_bytes()):
        raise ValueError("Unexpected evaluation inputs")
    if seed is None:
        yield unified_panel, unified_controls
        return
    original = unified_panel.VOICE
    with TemporaryDirectory() as tmp:
        voice = Path(tmp) / "remix.json"
        voice.write_text(json.dumps(list(_rename(json.loads(original.read_bytes()), seed))))
        try:
            unified_panel.VOICE = voice
            unified_panel.design.cache_clear()
            unified_panel.tables.cache_clear()
            unified_panel.grade.cache_clear()
            yield unified_panel, unified_controls
        finally:
            unified_panel.VOICE = original
            unified_panel.design.cache_clear()
            unified_panel.tables.cache_clear()
            unified_panel.grade.cache_clear()


def _generate(output, folder, retrained, seed):
    from projects.eeg.lab import ministral_confirm, program_run, task  # noqa: PLC0415

    digest = _weights(folder, retrained)
    adapter = folder / "adapter" if (folder / "adapter").is_dir() else folder
    with _panel(seed) as (panel, controls), TemporaryDirectory() as tmp:
        jobs = controls.requests("base") + panel.requests()
        if len(jobs) != 3456 or any(a[1] != b[1] for a, b in zip(jobs[:1728], jobs[1728:], strict=True)):
            raise ValueError("The two arms must receive identical questions")
        combined = Path(tmp) / "paired.jsonl"
        ministral_confirm.generate(adapter, combined, requests=jobs, retrained_sha256=digest)
        with (output / "base.jsonl").open("x") as base, (output / "train42.jsonl").open("x") as tuned:
            for row in program_run.verify(combined, jobs):
                (base if row["arm"] == "base" else tuned).write(task.encode(row) + "\n")


def _offline():
    # Docker can expose inactive tunnel devices even with --network none.
    return (
        Path("/.dockerenv").exists()
        and bool(os.statvfs("/").f_flag & os.ST_RDONLY)
        and not any(
            int(Path("/sys/class/net", name, "flags").read_text(), 0) & 1
            for _, name in socket.if_nameindex()
            if name != "lo"
        )
    )


def _score(seed):
    if not _offline():
        raise RuntimeError("Scoring requires the network-disabled Docker worker")
    with _panel(seed) as (panel, controls):
        arms = {
            "base": panel.score(Path("/inputs/base.jsonl"), expected=controls.requests("base")),
            "train42": panel.score(Path("/inputs/train42.jsonl")),
        }
        sys.stdout.write(json.dumps({"fresh_seed": seed, "inputs": panel.freeze(), "arms": arms}) + "\n")


def _copy(folder, names, source, local):
    for name in names:
        with (
            (local / name).open("rb") if local else urlopen(f"{source}/{name}", timeout=120) as src,
            (folder / name).open("xb") as dst,
        ):
            shutil.copyfileobj(src, dst)


def _common():
    return [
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
        "HF_HUB_DISABLE_IMPLICIT_TOKEN=1",
        "-e",
        "HF_HUB_DISABLE_TELEMETRY=1",
        "-e",
        "HF_HOME=/tmp/hf",
        "-e",
        "TORCHINDUCTOR_CACHE_DIR=/tmp/inductor",
        "-e",
        "PYTHONPATH=/work",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-w",
        "/work",
        *bind(ROOT / "projects/eeg", "/work/projects/eeg"),
        *bind(ROOT / "examples/sft/ministral3", "/work/examples/sft/ministral3"),
        *bind(
            ROOT / "agent-docs/eeg/transfer-study/epoch-lock.json",
            "/work/agent-docs/eeg/transfer-study/epoch-lock.json",
        ),
    ]


def _fit(output, tokenizer, check):
    with TemporaryDirectory() as tmp:
        _copy(Path(tmp), FILES, HUB, tokenizer)
        docker_run(
            *_common(),
            *(["--network", "none"] if check else ["--gpus", "1", "--ipc", "host"]),
            *bind(Path(tmp), "/tokenizer"),
            *bind(output, "/scratch", readonly=False),
            *bind(output, "/checkpoints", readonly=False),
            "--entrypoint",
            "python",
            IMAGE,
            "-m",
            "projects.eeg.lab.unified_fit",
            "/tokenizer",
            "42",
            *([] if check else ["--train-with-preflight", PREFLIGHT]),
        )
    if _digest(output / "ministral/preflight.json") != PREFLIGHT:
        raise ValueError("Unexpected seed-42 preflight")


def _regrade(directory, seed_args):
    mounts = []
    for arm in ARMS:
        path = directory / f"{arm}.jsonl"
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Expected a regular file at {path}")
        mounts.extend(bind(path.resolve(), f"/inputs/{path.name}"))
    if subprocess.run(
        ["docker", "image", "inspect", IMAGE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ).returncode:
        docker_run("pull", "--platform", "linux/amd64", IMAGE)
    return docker_run(
        *_common(),
        "--pull=never",
        "--network",
        "none",
        "--read-only",
        "--memory",
        "3400m",
        "--pids-limit",
        "100",
        "--cpus",
        "3",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,noexec,size=160m",
        "-e",
        "NVIDIA_VISIBLE_DEVICES=void",
        "-e",
        "OMP_NUM_THREADS=1",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-e",
        "HF_HUB_OFFLINE=1",
        *mounts,
        *WORKER,
        "--offline-worker",
        *seed_args,
        capture=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--answers", type=Path, help="Regrade base.jsonl and train42.jsonl offline")
    mode.add_argument("--retrain", action="store_true", help="Train a fresh seed-42 adapter, then evaluate")
    mode.add_argument("--check-only", action="store_true", help="Rebuild labels without training")
    mode.add_argument(
        "--generate-only", type=Path, help="Inside the GPU image, save text only to an existing directory"
    )
    mode.add_argument("--offline-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--local-adapter", type=Path, help="Flat published files or a serving directory")
    parser.add_argument("--retrained", type=Path, help="Trusted local seed-42 fit directory")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--fresh-seed", type=int, help="Remix the phrase assignments and use new condition names")
    parser.add_argument("--output", type=Path, help="Create this new results directory outside the checkout")
    args = parser.parse_args(argv)
    if args.offline_worker:
        _score(args.fresh_seed)
        return
    if (
        (args.tokenizer and not (args.retrain or args.check_only))
        or ((args.local_adapter or args.retrained) and (args.answers or args.retrain or args.check_only))
        or (args.local_adapter and args.retrained)
    ):
        parser.error("Conflicting model sources")
    if args.generate_only:
        if not (args.retrained or args.local_adapter):
            parser.error("Inside the image supply --local-adapter or --retrained")
        folder = args.retrained / "serving" if args.retrained else args.local_adapter
        _generate(args.generate_only, folder, bool(args.retrained), args.fresh_seed)
        return
    if args.output:
        output = args.output.resolve()
        if output.is_relative_to(ROOT):
            parser.error("Use an output directory outside the checkout")
        output.mkdir(mode=0o700)
    else:
        output = Path(mkdtemp(prefix="unified-", dir="/tmp"))
    sys.stdout.write(f"Results directory: {output}\n")
    sys.stdout.flush()
    if args.check_only or args.retrain:
        _fit(output, args.tokenizer, args.check_only)
        if args.check_only:
            sys.stdout.write("Checked seed-42 training and validation labels.\n")
            return
        args.retrained = output / "seed-42"
    seed_args = [] if args.fresh_seed is None else ["--fresh-seed", str(args.fresh_seed)]
    if not args.answers:
        with TemporaryDirectory() as tmp:
            if args.retrained:
                source = args.retrained.resolve()
                mode_args = ["--retrained", "/adapter"]
            else:
                source = Path(tmp)
                if args.local_adapter:
                    source = args.local_adapter.resolve()
                else:
                    _copy(
                        source, ["checkpoint.json", "adapter_config.json", "adapter_model.safetensors"], SOURCE, None
                    )
                mode_args = ["--local-adapter", "/adapter"]
            docker_run(
                *_common(),
                "--gpus",
                "1",
                *bind(source, "/adapter"),
                *bind(output, "/out", readonly=False),
                *WORKER,
                "--generate-only",
                "/out",
                *mode_args,
                *seed_args,
            )
    report = json.loads(_regrade(args.answers or output, seed_args))
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for arm, result in report["arms"].items():
        counts = result["scores"]["all"]
        sys.stdout.write(
            f"{arm}: {counts['complete']}/144 complete blocks, {counts.get('ok', 0)}/1728 queries correct\n"
        )


if __name__ == "__main__":
    main()
