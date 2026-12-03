"""Re-run the locked three-seed spectral evaluation on one NVIDIA Docker host."""

import argparse
import json
import re
import signal
import subprocess
import tarfile
import tempfile
import time
from hashlib import file_digest, sha256
from pathlib import Path

EVALUATOR_RUNTIME_PATHS = ("examples", "halo", "packages", "projects", "pyproject.toml", "scripts", "uv.lock")
LOCKED_EVALUATOR_RUNTIME = {
    "aec4d84d243f796f181210337a41f3cafd247fa2": "5247ecdd4c106981022f0d747a4c5152c83db2717b678ebe81884f3c63fa06bb",
}


def bind(path: Path, target: str, *, readonly: bool = True) -> list[str]:
    return ["-v", f"{path}:{target}" + (":ro" if readonly else "")]


def docker_run(*args: str, capture: bool = False) -> str:
    result = subprocess.run(["docker", *args], check=True, text=True, stdout=subprocess.PIPE if capture else None)
    return result.stdout if capture else ""


def archive_checkout(repo: Path, revision: str, destination: Path, paths: tuple[str, ...] = ()) -> None:
    destination.mkdir()
    with tempfile.TemporaryFile() as stream:
        subprocess.run(["git", "-C", str(repo), "archive", revision, "--", *paths], stdout=stream, check=True)
        stream.seek(0)
        with tarfile.open(fileobj=stream) as archive:
            archive.extractall(destination, filter="data")


def resolve_evaluator(repo: Path, locked_revision: str, projection: str | None) -> tuple[str, tuple[str, ...]]:
    if projection is None:
        return locked_revision, ()
    source = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--verify", "--end-of-options", f"{projection}^{{commit}}"],
        text=True,
    ).strip()
    entries = subprocess.check_output(
        ["git", "-C", str(repo), "ls-tree", "-z", source, "--", *EVALUATOR_RUNTIME_PATHS]
    )
    expected = LOCKED_EVALUATOR_RUNTIME.get(locked_revision)
    if expected != sha256(entries).hexdigest():
        raise ValueError("The projected checkout does not contain the locked evaluator runtime")
    return source, EVALUATOR_RUNTIME_PATHS


def relative_input(root: Path, name: str) -> Path:
    if Path(name).is_absolute() or not name or ".." in Path(name).parts or Path(name) == Path("."):
        raise ValueError("Protocol paths must be relative to the staged inputs")
    return (root / name).resolve(strict=True)


def wait_for_server(server: str) -> None:
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if docker_run("inspect", "--format", "{{.State.Running}}", server, capture=True).strip() != "true":
            raise RuntimeError("The locked vLLM server stopped during startup")
        ready = subprocess.run(
            [
                "docker",
                "exec",
                server,
                "python",
                "-c",
                "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).close()",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if ready.returncode == 0:
            return
        time.sleep(4)
    raise TimeoutError("The locked vLLM server did not become ready in 600 seconds")


def query_gpus(server: str) -> list[dict[str, str]] | None:
    try:
        result = subprocess.run(
            ["docker", "exec", server, "nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except subprocess.TimeoutExpired:
        return None
    if result.returncode or not result.stdout.strip():
        return None
    rows = [line.split(",") for line in result.stdout.splitlines()]
    if any(len(row) != 2 or not all(field.strip() for field in row) for row in rows):
        return None
    return [{"model": name.strip(), "driver": driver.strip()} for name, driver in rows]


def run(args: argparse.Namespace) -> None:
    started = time.monotonic()
    protocol = args.protocol.resolve(strict=True)
    payload = protocol.read_bytes()
    if sha256(payload).hexdigest() != args.protocol_sha256:
        raise ValueError("Protocol digest differs from its recorded SHA-256")
    plan = json.loads(payload)
    revision = plan["candidate_commit"]
    reps = plan["repetitions"]
    if plan["split"] != "blind_test" or not re.fullmatch(r"[a-f0-9]{40}", revision) or len(reps) != 3:
        raise ValueError("Expected a locked blind-test protocol with three repetitions")
    archive_names = [rep["archive"] for rep in reps]
    if len(set(archive_names)) != 3 or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in archive_names):
        raise ValueError("Each repetition must name a separate archive directory")
    image = plan["evaluator_image"]
    launch = plan["server_argv"]
    separator = launch.index("--")
    server_image, server_command = launch[separator - 1], launch[separator + 1 :]
    if not all(
        re.fullmatch(r"public\.ecr\.aws/whitecircle/halo@sha256:[a-f0-9]{64}", ref) for ref in (image, server_image)
    ) or server_command[:2] != ["vllm", "serve"]:
        raise ValueError("Expected pinned public Halo images and the locked vLLM command")

    repo = Path(__file__).resolve().parents[3]
    report_revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    evaluator_source, evaluator_paths = resolve_evaluator(repo, revision, args.evaluator_projection)
    scratch = args.scratch.resolve()
    if scratch.is_relative_to(repo) or scratch.is_relative_to(protocol.parent):
        raise ValueError("Use a new scratch directory outside the checkout and locked inputs")
    scratch.mkdir()
    (scratch / "revisions.json").write_text(
        json.dumps({"evaluator": revision, "evaluator_source": evaluator_source, "report": report_revision}) + "\n"
    )
    cohort = args.cohort.resolve(strict=True)
    freeze = args.freeze.resolve(strict=True)
    isolation = relative_input(protocol.parent, plan["sealed_isolation"]["path"])
    bundles = [relative_input(protocol.parent, rep["bundle"]) for rep in reps]
    training = [relative_input(protocol.parent, rep["run_inputs"]) for rep in reps]
    prefix = ["run", "--rm", "--platform", "linux/amd64"]
    inputs = bind(cohort, "/pilot") + bind(freeze, "/expected-freeze.json")
    locked = bind(protocol, "/locked/protocol.json") + bind(isolation, "/locked/" + plan["sealed_isolation"]["path"])
    with tempfile.TemporaryDirectory(prefix="eeg-replay-", dir=scratch) as temporary:
        root = Path(temporary)
        archive_checkout(repo, evaluator_source, root / "evaluator", evaluator_paths)
        archive_checkout(repo, report_revision, root / "reports")
        eval_code = bind(root / "evaluator", "/source") + ["-w", "/source", "--entrypoint", "python"]
        report_code = bind(root / "reports", "/source") + ["-w", "/source", "--entrypoint", "python"]
        server_mounts, report_mounts = [], []
        for rep, bundle, state in zip(reps, bundles, training, strict=True):
            seed = rep["training_seed"]
            target = f"/adapter-{seed}"
            server_mounts += bind(bundle, target)
            report_mounts += bind(bundle, "/locked/" + rep["bundle"])
            for name in ("inputs.json", "training.yaml"):
                report_mounts += bind(state / name, f"/locked/{rep['run_inputs']}/{name}")
            docker_run(
                *prefix,
                "--network",
                "none",
                *eval_code,
                *inputs,
                *bind(bundle, target),
                *bind(protocol, "/protocol.json"),
                *bind(isolation, "/isolation.json"),
                *bind(state / "inputs.json", "/training-inputs.json"),
                image,
                "-m",
                "projects.eeg.halo.node_score",
                "--cohort",
                "/pilot",
                "--expected-freeze",
                "/expected-freeze.json",
                "--bundle",
                target,
                "--receipt-sha256",
                rep["receipt_sha256"],
                "--evaluator-commit",
                revision,
                "--protocol",
                "/protocol.json",
                "--protocol-sha256",
                args.protocol_sha256,
                "--isolation-receipt",
                "/isolation.json",
                "--training-inputs",
                "/training-inputs.json",
                "preflight",
                "--sampling-seed",
                str(rep["sampling_seed"]),
            )
        docker_run(
            *prefix,
            "--network",
            "none",
            *report_code,
            *inputs,
            *locked,
            *report_mounts,
            image,
            "-m",
            "projects.eeg.halo.repeated_comparison",
            "--cohort",
            "/pilot",
            "--expected-freeze",
            "/expected-freeze.json",
            "--protocol",
            "/locked/protocol.json",
            "--protocol-sha256",
            args.protocol_sha256,
            "--check-only",
        )
        if args.check_only:
            return

        network = root.name
        server = network + "-server"
        docker_run("network", "create", network)
        try:
            cache = scratch / "public-hf-cache"
            cache.mkdir()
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
                "HF_HOME=/hf-cache",
                "-e",
                "HF_HUB_DISABLE_IMPLICIT_TOKEN=1",
                "-e",
                "VLLM_ALLOW_RUNTIME_LORA_UPDATING=0",
                *bind(cache, "/hf-cache", readonly=False),
                *server_mounts,
                "--entrypoint",
                server_command[0],
                server_image,
                *server_command[1:],
            )
            wait_for_server(server)
            gpus = query_gpus(server)
            for rep, bundle in zip(reps, bundles, strict=True):
                archive = scratch / rep["archive"]
                archive.mkdir()
                report_mounts += bind(archive, "/locked/" + rep["archive"])
                mounted_bundle = f"/adapter-{rep['training_seed']}"
                for arm, alias in (("base", plan["base_alias"]), ("trained", "eeg-sft-" + rep["receipt_sha256"])):
                    docker_run(
                        *prefix,
                        "--network",
                        network,
                        "-e",
                        "HALO_EVAL_EXTRA_BODY=" + json.dumps({"seed": rep["sampling_seed"]}),
                        *eval_code,
                        *inputs,
                        *bind(bundle, mounted_bundle),
                        *bind(archive, "/archive", readonly=False),
                        image,
                        "-m",
                        "projects.eeg.halo.evaluate",
                        "--training_config",
                        "/pilot/trusted/evaluation.yaml",
                        "--dataset",
                        "/pilot/trusted/blind_test.jsonl",
                        "--context_fields",
                        "task_id",
                        "--answer_field",
                        "verifier_spec",
                        "--id_field",
                        "task_id",
                        "--base_url",
                        f"http://{server}:8000/v1",
                        "--api_key",
                        "node-local",
                        "--model",
                        alias,
                        "--num_examples",
                        "0",
                        "--num_samples",
                        "1",
                        "--max_workers",
                        str(plan["max_workers"]),
                        "--checkpoint-bundle",
                        mounted_bundle,
                        "--checkpoint-base-alias",
                        plan["base_alias"],
                        "--checkpoint-receipt-sha256",
                        rep["receipt_sha256"],
                        "--output_path",
                        f"/archive/{arm}-results.json",
                        "--save_trajectories",
                        f"/archive/{arm}-trajectories.jsonl",
                    )
        finally:
            subprocess.run(["docker", "stop", "--time", "10", server], check=False, stdout=subprocess.DEVNULL)
            with (scratch / "server.log").open("w") as log:
                subprocess.run(["docker", "logs", server], check=False, stdout=log, stderr=subprocess.STDOUT)
            subprocess.run(["docker", "rm", "-f", server], check=False, stdout=subprocess.DEVNULL)
            subprocess.run(["docker", "network", "rm", network], check=False, stdout=subprocess.DEVNULL)
        docker_run(
            *prefix,
            "--network",
            "none",
            *report_code,
            *inputs,
            *locked,
            *report_mounts,
            *bind(scratch, "/output", readonly=False),
            image,
            "-m",
            "projects.eeg.halo.repeated_comparison",
            "--cohort",
            "/pilot",
            "--expected-freeze",
            "/expected-freeze.json",
            "--protocol",
            "/locked/protocol.json",
            "--protocol-sha256",
            args.protocol_sha256,
            "--output",
            "/output/report.json",
        )
    with (scratch / "report.json").open("rb") as stream:
        report_sha256 = file_digest(stream, "sha256").hexdigest()
    with (scratch / "replay-execution.json").open("x") as stream:
        json.dump(
            {
                "evaluator_image": image,
                "gpus": gpus,
                "protocol_sha256": args.protocol_sha256,
                "report_sha256": report_sha256,
                "server_image": server_image,
                "wall_seconds": round(time.monotonic() - started, 3),
            },
            stream,
            indent=2,
            sort_keys=True,
        )
        stream.write("\n")


if __name__ == "__main__":

    def interrupt(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cohort", "freeze", "protocol", "scratch"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--evaluator-projection", help="A commit containing the exact locked evaluator runtime trees")
    parser.add_argument("--check-only", action="store_true", help="Run all input checks without starting vLLM")
    run(parser.parse_args())
