"""Evaluate both models inside the pinned Linux image without an inner Docker daemon."""

import argparse
import ctypes
import errno
import io
import json
import os
import resource
import socket
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from projects.eeg.lab import unified_judge as judge


class _Text:
    def __init__(self, path):
        self.data = path.read_bytes()

    def open(self, mode):
        if mode != "rb":
            raise ValueError(mode)
        return io.BytesIO(self.data)

    def read_bytes(self):
        return self.data


def _restrict():
    """After loading the fixed inputs, permit only in-memory work and inherited stdio."""
    for limit, bound in ((resource.RLIMIT_CPU, 180), (resource.RLIMIT_AS, 3400 << 20), (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(limit, (bound, bound))
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    deny = 0x00050000 | errno.EPERM
    allow = 0x7FFF0000
    ctx = ctypes.c_void_p(lib.seccomp_init(deny))
    if not ctx.value:
        raise RuntimeError("Cannot initialize isolated grader")
    calls = (
        "read write close fstat lseek brk mmap munmap mremap mprotect madvise futex clock_gettime "
        "gettimeofday time getrandom getpid gettid rt_sigaction rt_sigprocmask rt_sigreturn exit exit_group"
    )
    for name in calls.split():
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if number < 0 or lib.seccomp_rule_add(ctx, allow, number, 0):
            raise RuntimeError("Cannot configure isolated grader")
    status = lib.seccomp_load(ctx)
    if status:
        raise RuntimeError(f"Cannot isolate grader ({status})")
    lib.seccomp_release(ctx)
    for probe in (socket.socket, lambda: os.open("/dev/null", os.O_RDONLY)):
        try:
            probe()
        except PermissionError:
            continue
        raise RuntimeError("Expected network and file access to fail")


def _worker(folder, seed):
    with judge._panel(seed) as (panel, controls):
        inputs = panel.freeze()
        jobs = {"base": controls.requests("base"), "train42": panel.requests()}
        files = {arm: _Text(folder / f"{arm}.jsonl") for arm in judge.ARMS}
        # The process cannot read files after this point. Use cached design and tables.
        from projects.eeg.lab import paired_tasks  # noqa: PLC0415

        probe = paired_tasks.gold(panel.design()["0-se-0-0"][0])
        os.closerange(3, 65536)
        _restrict()
        if panel.grade(0, "se", "0", probe) != "ok":
            raise RuntimeError("Reference query failed inside the restricted worker")
        arms = {arm: panel.score(files[arm], expected=jobs[arm]) for arm in judge.ARMS}
        sys.stdout.write(json.dumps({"fresh_seed": seed, "inputs": inputs, "arms": arms}) + "\n")
        sys.stdout.flush()
        os._exit(0)  # No interpreter cleanup can open paths after isolation.


def rescore(folder, seed=None):
    args = [] if seed is None else ["--fresh-seed", str(seed)]
    output = subprocess.check_output(
        [sys.executable, "-B", "-m", "projects.eeg.lab.unified_node", "--worker", str(folder.resolve()), *args],
        cwd=judge.ROOT,
        stdin=subprocess.DEVNULL,
        env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1"},
        timeout=240,
    )
    return json.loads(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--answers", type=Path)
    mode.add_argument("--local-adapter", type=Path)
    mode.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--fresh-seed", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        _worker(args.worker, args.fresh_seed)
        return
    output = args.output or Path(mkdtemp(prefix="eeg-", dir="/tmp"))
    if args.output:
        if output.resolve().is_relative_to(judge.ROOT):
            parser.error("Choose an empty location outside the checkout")
        output.mkdir(mode=0o700)
    if not args.answers:
        with TemporaryDirectory() as tmp:
            adapter = args.local_adapter or Path(tmp)
            if not args.local_adapter:
                judge._copy(
                    adapter,
                    ["checkpoint.json", "adapter_config.json", "adapter_model.safetensors"],
                    judge.SOURCE,
                    None,
                )
            judge._generate(output, adapter, False, args.fresh_seed)
    report = rescore(args.answers or output, args.fresh_seed)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for arm, result in report["arms"].items():
        counts = result["scores"]["all"]
        sys.stdout.write(f"{arm}: {counts['complete']}/144 blocks, {counts.get('ok', 0)}/1728 queries correct\n")
    sys.stdout.write(f"Report saved to {output}\n")


if __name__ == "__main__":
    main()
