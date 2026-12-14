"""Regrade the released direct study offline or collect separate, fresh responses."""

import argparse
import json
import shlex
import sys
from hashlib import file_digest
from pathlib import Path

from projects.eeg.evaluation.wording_overlap import checked
from projects.eeg.halo.release_eval import EVIDENCE, PROTOCOL_SHA256
from projects.eeg.halo.replay_sealed_on_node import bind
from projects.eeg.lab import report, run

PINS = report.MANIFEST.with_name("direct.sha256")
GROUPS = {"qwen": ("base", "spectral", "direct"), "large": ("large",), "ablation": ("ablation",)}
SERVING = {"direct": "candidate/serving", "ablation": "control/candidate/serving"}


def _verify(path, digest):
    if path.is_symlink():
        raise ValueError(f"Unexpected symlink {path}")
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Digest mismatch for {path}")


def _adapter(path, digest):
    receipt = json.loads(checked(path / "checkpoint.json", digest))
    files = receipt["adapter"]
    if (
        files.keys() != {"adapter_config.json", "adapter_model.safetensors"}
        or {p.name for p in (path / "adapter").iterdir()} != files.keys()
    ):
        raise ValueError("Unexpected adapter receipt")
    for name, expected in files.items():
        _verify(path / "adapter" / name, expected)


def verify(kit, archived):
    pins = {}
    for line in PINS.read_text().splitlines():
        digest, name = line.split()
        if name in pins or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid direct study digest list")
        pins[name] = digest
    aliases = dict(report.ALIASES)
    for arm, path in SERVING.items():
        digest = pins[path + "/checkpoint.json"]
        _adapter(kit / path, digest)
        if aliases.setdefault(arm, "eeg-sft-" + digest) != "eeg-sft-" + digest:
            raise ValueError("Unexpected adapter digest")
    if archived:
        if not all(f"answers/{name}.jsonl" in pins for name in GROUPS):
            raise ValueError("Missing answer digest")
        for name, digest in pins.items():
            _verify(kit / name, digest)
    if (kit / "fixed/panels.json").read_bytes() != report.MANIFEST.read_bytes():
        raise ValueError("Wrong frozen manifest")
    return {g: {arm: aliases[arm] for arm in arms} for g, arms in GROUPS.items()}


def server(kit, group, models, spectral):
    image, _, executable, *args = json.loads(checked(EVIDENCE / "replay-protocol.json", PROTOCOL_SHA256))[
        "server_argv"
    ]
    command = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "1",
        "--ipc",
        "host",
        "-p",
        "127.0.0.1:8000:8000",
        "-e",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN=1",
        "-e",
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING=0",
        "--entrypoint",
        executable,
    ]
    if group == "large":
        return command + [
            image,
            "serve",
            "Qwen/Qwen3-30B-A3B-Instruct-2507",
            "--revision",
            "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe",
            "--served-model-name",
            models["large"],
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "4096",
            "--max-num-seqs",
            "96",
            "--enforce-eager",
        ]
    args = args[: args.index("--lora-modules") + 1]
    if group == "qwen":
        _adapter(spectral, models["spectral"].removeprefix("eeg-sft-"))
    for arm, alias in models.items():
        if arm != "base":
            path = spectral if arm == "spectral" else kit / SERVING[arm]
            target = f"/locked/{arm}/serving"
            command += bind(path.resolve(), target)
            args.append(f"{alias}={target}/adapter")
    return command + [image, *args]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("output", nargs="?", type=Path, help="New report file, or directory for --collect")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--server", choices=GROUPS, help="Print a host launch command")
    modes.add_argument("--collect", choices=GROUPS, help="Collect fresh answers from localhost:8000")
    modes.add_argument("--fresh", type=Path, help="Regrade a separate directory of fresh answer files")
    parser.add_argument("--spectral", type=Path, help="Primary study serving directory for --server qwen")
    args = parser.parse_args(argv)
    if bool(args.server) == bool(args.output) or bool(args.spectral) != (args.server == "qwen"):
        parser.error("Provide OUTPUT except with --server. Provide --spectral only and always with --server qwen.")
    archived = not (args.server or args.collect or args.fresh)
    models = verify(args.kit, archived)
    fixed = args.kit / "fixed"
    if args.server:
        sys.stdout.write(shlex.join(server(args.kit, args.server, models[args.server], args.spectral)) + "\n")
        return
    if args.collect:
        args.output.mkdir(parents=True, exist_ok=True)
        run.run(
            fixed,
            list(json.loads(report.MANIFEST.read_bytes())),
            models[args.collect],
            args.output / f"{args.collect}.jsonl",
            "http://127.0.0.1:8000/v1",
            workers=36,
        )
        return
    directory = args.fresh or args.kit / "answers"
    result = report.score(fixed, [directory / f"{group}.jsonl" for group in GROUPS])
    for archive, expected in zip(result["archives"], models.values(), strict=True):
        if archive["header"]["models"] != expected:
            raise ValueError("Answer groups differ from expected models")
    with args.output.open("x") as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    sys.stdout.write(f"{'Verified release' if archived else 'User-supplied'} responses regraded in {args.output}\n")


if __name__ == "__main__":
    main()
