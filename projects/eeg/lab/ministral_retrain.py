"""Repeat the seed-42 Halo fit or run its exact tokenizer and label preflight without a GPU."""

import argparse
import os
import shutil
import sys
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from urllib.request import urlopen

from projects.eeg.halo.replay_sealed_on_node import bind, docker_run
from projects.eeg.lab.ministral_judge import IMAGE, ROOT

HUB = "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16/resolve/ef287ce8b4b5f858eaf679e9d6402265beb8624f"
PREFLIGHT = "66583220177110a008974772969d658b4fe9bb3dfa461117bfaee37b1b20c9c2"
FILES = (
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "tekken.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    output = Path(mkdtemp(prefix="ministral-fit-", dir="/tmp"))
    sys.stdout.write(f"Output directory: {output}\n")
    sys.stdout.flush()
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for name in FILES:
            with (
                (args.tokenizer / name).open("rb") if args.tokenizer else urlopen(f"{HUB}/{name}", timeout=120) as src,
                (stage / name).open("xb") as dst,
            ):
                shutil.copyfileobj(src, dst)
        # The container supplies the matching training entrypoint and Halo library.
        mounts = []
        for rel in ("projects/eeg", "examples/sft/ministral3", "agent-docs/eeg/transfer-study/varied-lock.json"):
            mounts.extend(bind(ROOT / rel, "/work/" + rel))
        docker_run(
            "run",
            "--rm",
            "--platform",
            "linux/amd64",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            *(["--network", "none"] if args.check_only else ["--gpus", "1", "--ipc", "host"]),
            "-e",
            "HOME=/tmp",
            "-e",
            "USER=halo",
            "-e",
            "TORCHINDUCTOR_CACHE_DIR=/tmp/inductor",
            "-e",
            "HF_HOME=/tmp/hf",
            "-e",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN=1",
            "-e",
            "HF_HUB_DISABLE_TELEMETRY=1",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONPATH=/work",
            "-w",
            "/work",
            *mounts,
            *bind(stage, "/tokenizer"),
            *bind(output, "/checkpoints", readonly=False),
            *bind(output, "/scratch", readonly=False),
            "--entrypoint",
            "python",
            IMAGE,
            "-m",
            "projects.eeg.lab.ministral_fit",
            "--tokenizer",
            "/tokenizer",
            *(["--prepare-only"] if args.check_only else ["--preflight-sha256", PREFLIGHT]),
        )
    if args.check_only:
        with (output / "ministral/preflight.json").open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != PREFLIGHT:
                raise ValueError("Label preflight mismatch")
        sys.stdout.write("Checked the frozen training and validation labels.\n")


if __name__ == "__main__":
    main()
