"""Run the stock checklist evaluator on the pinned synthetic pilot via a loopback file exchange."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from projects.eeg.evaluation.checklist import checklist_provenance, locked_checklist_prompt
from projects.eeg.halo.bundle import verify_pilot_bundle

_MODEL = "openai/gpt-5.4"
_SEED = int(os.environ.get("EEG_NATIVE_PASS", "1042"))
if _SEED not in (1042, 1043, 1044):
    raise ValueError("Unknown native pass")
_SYNTHETIC = {
    "cases": 48,
    "dataset_sha256": "122c78eda7b509e001c39e3c6e692837c9b0bb74d7d407749d2f1e0200fe1faa",
    "freeze_sha256": "d6b12d081f349f888dbc473f78b8f14eec1b82dafdb2750dc9715fff581ffa16",
    "evaluation_config_sha256": "f0bdbeb9f701597f9d847b5b7d2cf7dc5974f1b1cc3dbc641d8a85cfce3980ae",
}
_BLIND = _SYNTHETIC | {
    "dataset_sha256": "21883d7973dfd4a91f11fbb0f8df9f1d366529ede743ad6cd3531caf98d844c0",
    "freeze_sha256": "2e18a8bccd85cc833962aa209ba8808a7e3a91989654bbf2580e2d49bc889287",
}
_BAD_REQUEST = b'{"error":{"message":"Offline exchange failed","type":"invalid_request_error"}}'


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):  # noqa: N802
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.path != "/v1/chat/completions" or self.headers.get("Transfer-Encoding") or not 0 < size <= 2**20:
                raise ValueError("Unsupported request")
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError("Incomplete request")
            response = self.server.exchange(body)
            status = 200
        except (OSError, ValueError, TypeError, KeyError, IndexError, RecursionError):
            self.server.failed.set()
            status, response = 400, _BAD_REQUEST
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)


class _Exchange(ThreadingHTTPServer):
    def __init__(self, queue: Path, wait: float):
        self.queue = queue
        self.wait = wait
        self.lock = threading.Lock()
        self.failed = threading.Event()
        super().__init__(("127.0.0.1", 0), _Handler)

    def exchange(self, body: bytes) -> bytes:
        data = json.loads(body)
        if (
            data["model"] != _MODEL
            or data["seed"] != _SEED
            or data["messages"][0]["role"] != "system"
            or data["messages"][0]["content"] != locked_checklist_prompt("v4")
            or not isinstance(data["tools"], list)
            or not data["tools"]
        ):
            raise ValueError("Unexpected evaluator input")
        digest = hashlib.sha256(body).hexdigest()
        request = self.queue / f"{digest}.request"
        reply = self.queue / f"{digest}.reply"
        error = self.queue / f"{digest}.error"
        with self.lock:
            if request.exists():
                if request.read_bytes() != body:
                    raise ValueError("Mismatched cached request")
            else:
                with tempfile.NamedTemporaryFile(dir=self.queue, delete=False) as pending:
                    pending.write(body)
                os.replace(pending.name, request)
        deadline = time.monotonic() + self.wait
        while time.monotonic() < deadline:
            if error.exists():
                raise ValueError("Host declined exchange")
            if reply.exists():
                raw = reply.read_bytes()
                if not isinstance(json.loads(raw)["choices"][0]["message"], dict):
                    raise ValueError("Bad reply")
                return raw
            time.sleep(0.05)
        raise TimeoutError("No reply")


@contextmanager
def serve(queue: Path, wait: float = 180):
    with _Exchange(queue, wait) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def _isolated() -> bool:
    links = Path("/sys/class/net").iterdir()
    if {link.name for link in links if link.is_dir() and int((link / "flags").read_text(), 16) & 1} != {"lo"}:
        return False
    for line in Path("/proc/net/route").read_text().splitlines()[1:]:
        route = line.split()
        if int(route[7], 16) == 0 and int(route[3], 16) & 1:
            return False
    ipv6 = Path("/proc/net/ipv6_route")
    if ipv6.exists():
        for line in ipv6.read_text().splitlines():
            route = line.split()
            # Linux keeps an inactive default reject entry on lo.
            if int(route[1], 16) == 0 and int(route[8], 16) & 1:
                return False
    return True


def main() -> None:
    if not _isolated():
        raise RuntimeError("Run inside Docker with --network none")
    pilot, queue, archive = Path("/pilot"), Path("/queue"), Path("/out")
    freeze = pilot / "trusted/freeze.json"
    expected_panel = _BLIND if os.environ.get("EEG_NATIVE_BLIND") == "1" else _SYNTHETIC
    if hashlib.sha256(freeze.read_bytes()).hexdigest() != expected_panel["freeze_sha256"]:
        raise ValueError("Expected frozen synthetic pilot")
    if verify_pilot_bundle(pilot, freeze) != expected_panel:
        raise ValueError("Synthetic pilot identity mismatch")
    results = archive / "checklist-results.json"
    trajectories = archive / "checklist-trajectories.jsonl"
    receipt = archive / "run.json"
    if any(path.exists() for path in (results, trajectories, receipt)):
        raise FileExistsError("Use a fresh output directory")
    env = os.environ.copy()
    env.update(
        HALO_EVAL_EXTRA_BODY=json.dumps({"seed": _SEED}),
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
        HF_HUB_OFFLINE="1",
    )
    with serve(queue) as server:
        cmd = [
            sys.executable,
            "-m",
            "projects.eeg.halo.evaluate",
            "--checklist-control",
            "--training_config",
            str(pilot / "trusted/evaluation.yaml"),
            "--dataset",
            str(pilot / "trusted/development.jsonl"),
            "--context_fields",
            "task_id",
            "--answer_field",
            "verifier_spec",
            "--id_field",
            "task_id",
            "--base_url",
            f"http://127.0.0.1:{server.server_port}/v1",
            "--api_key",
            "node-local",
            "--model",
            _MODEL,
            "--num_examples",
            "0",
            "--num_samples",
            "1",
            "--max_workers",
            "4",
            "--request_timeout",
            "195",
            "--output_path",
            str(results),
            "--save_trajectories",
            str(trajectories),
        ]
        subprocess.run(cmd, check=True, env=env)
    meta, *rows = map(json.loads, trajectories.read_bytes().splitlines())
    expected = {item["task_id"] for item in json.loads(freeze.read_bytes())["inputs"]}
    if (
        server.failed.is_set()
        or meta["type"] != "meta"
        or len(rows) != len(expected)
        or {row["id"] for row in rows} != expected
        or any(row["generation_error"] or row["type"] != "episode" for row in rows)
    ):
        raise ValueError("Incomplete checklist run")
    record = {
        "model": _MODEL,
        "requested_seed": _SEED,
        "workers": 4,
        "request_timeout": 195,
        "cohort": expected_panel,
        "checklist": checklist_provenance(),
        "archive_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (results, trajectories)
        },
    }
    with receipt.open("x") as output:
        json.dump(record, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
