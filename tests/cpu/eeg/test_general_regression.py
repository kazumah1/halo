"""Keep native correctness distinct from answer-format and length failures."""

import json
from argparse import Namespace
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

diagnostic = pytest.importorskip("projects.eeg.halo.general_regression", exc_type=ModuleNotFoundError)


@pytest.mark.parametrize(
    ("response", "completed", "capped", "success", "letter", "status"),
    [
        ("B", True, False, True, "B", "correct"),
        ("D", True, False, False, "D", "parsed_wrong"),
        ("B", False, True, False, "B", "length_capped"),
        ("Answer: B", True, False, False, None, "unparsed"),
        ("Statement (i) is true. Answer: B", True, False, False, "I", "choice_not_offered"),
    ],
)
def test_native_exam_outcomes_keep_the_first_parsed_letter(response, completed, capped, success, letter, status):
    episode = {
        "id": "fixture",
        "info": {"completed": completed},
        "stats": {"length_capped": capped},
        "success": success,
    }
    assert diagnostic._classify(episode, {"content": response}, "B") == {
        "correct": success,
        "letter": letter,
        "status": status,
    }


def test_mmlu_diagnostic_refuses_global_sampling_overlay(monkeypatch):
    monkeypatch.setenv("HALO_EVAL_EXTRA_BODY", '{"seed":1042}')
    with pytest.raises(ValueError, match="requires an empty"):
        diagnostic.run(Namespace())


@pytest.mark.parametrize("mutation", ["alias", "receipt", "overlay"])
def test_native_archive_requires_checkpoint_identity(tmp_path, mutation):
    case = {"id": "fixture", "subject": "formal_logic", "prompt": "Question?", "choices": list("wxyz"), "answer": 1}
    system = diagnostic.ExamQAEnvironment.EXAM_SYSTEM_PROMPT.format(search_instruction="")
    provenance = {"base_alias": "base", "adapter_alias": "adapter", "checkpoint_receipt_sha256": "d" * 64}
    metadata = {
        "type": "meta",
        "env_type": "exam_qa",
        "system_prompt": system,
        "tools": [],
        "num_samples": 1,
        "max_turns": 1,
        "model": "adapter",
        "rollout": {"model_name": "adapter", "backend": "vllm", "temperature": 0, "max_tokens": 64},
        "dataset": "mmlu.jsonl",
        "mmlu_request_overlay": {},
        diagnostic.PROVENANCE_KEY: provenance | {"endpoint_sha256": "e" * 64, "vllm_version": "0.32.0"},
    }
    episode = {
        "type": "episode",
        "index": 0,
        "sample_index": 0,
        "id": case["id"],
        "group": case["subject"],
        "info": {"completed": True},
        "stats": {"length_capped": False},
        "success": True,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Question?\n\nChoices:\nA. w\nB. x\nC. y\nD. z"},
            {"role": "assistant", "content": "B"},
        ],
    }
    path = tmp_path / "exam.jsonl"

    def write_run():
        path.write_text("".join(json.dumps(row) + "\n" for row in (metadata, episode)))

    write_run()
    _, accepted, _ = diagnostic._read_run(path, [case], provenance, "adapter", 64)
    assert accepted["fixture"]["correct"] is True
    if mutation == "alias":
        metadata["model"] = "base"
    elif mutation == "receipt":
        metadata[diagnostic.PROVENANCE_KEY]["checkpoint_receipt_sha256"] = "a" * 64
    else:
        metadata["mmlu_request_overlay"] = {"seed": 42}
    write_run()
    with pytest.raises(ValueError, match="provenance"):
        diagnostic._read_run(path, [case], provenance, "adapter", 64)


def test_native_loopback_preserves_cutoff_and_format_failures(tmp_path, monkeypatch):
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    rows = [
        {
            "id": f"case-{i}",
            "subject": "formal_logic",
            "prompt": f"Question {i}?",
            "choices": list("abcd"),
            "answer": 1,
        }
        for i in range(2)
    ]
    dataset = "".join(json.dumps(row) + "\n" for row in rows).encode()
    dataset_sha = sha256(dataset).hexdigest()
    monkeypatch.setattr(diagnostic, "DATASET_SHA256", dataset_sha)
    (frozen / "mmlu.jsonl").write_bytes(dataset)
    (frozen / "freeze.json").write_text(
        json.dumps(
            {
                "revision": diagnostic.REVISION,
                "source_sha256": diagnostic.SUBJECTS,
                "dataset_sha256": dataset_sha,
                "case_ids": [row["id"] for row in rows],
            }
        )
    )

    bundle = tmp_path / "serving"
    adapter = bundle / "adapter"
    adapter.mkdir(parents=True)
    files = {"adapter_config.json": b"{}", "adapter_model.safetensors": b"mock"}
    for name, data in files.items():
        (adapter / name).write_bytes(data)
    receipt = json.dumps(
        {
            "base_model": "mock/base",
            "model_revision": "a" * 40,
            "step": 24,
            "training_inputs_sha256": "b" * 64,
            "adapter": {name: sha256(data).hexdigest() for name, data in files.items()},
        }
    ).encode()
    (bundle / "checkpoint.json").write_bytes(receipt)
    receipt_sha = sha256(receipt).hexdigest()
    trained = f"eeg-sft-{receipt_sha}"
    requests = []

    class Stub(BaseHTTPRequestHandler):
        def send_payload(self, payload):
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/version":
                self.send_payload({"version": "0.32.0"})
            else:
                self.send_payload(
                    {
                        "object": "list",
                        "data": [
                            {"object": "model", "id": "base", "root": "mock/base"},
                            {"object": "model", "id": trained, "root": str(adapter), "parent": "base"},
                        ],
                    }
                )

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            alias = body["model"]
            first_case = body["messages"][-1]["content"].startswith("Question 0?")
            cutoff = alias == trained and first_case
            self.send_payload(
                {
                    "id": "mock",
                    "created": 0,
                    "object": "chat.completion",
                    "model": alias,
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "length" if cutoff else "stop",
                            "message": {
                                "role": "assistant",
                                "content": "B" if alias == "base" or cutoff else "Answer: B",
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 16, "completion_tokens": 3, "total_tokens": 19},
                }
            )

    monkeypatch.setenv("OPENAI_API_KEY", "local-mock")
    monkeypatch.delenv("HALO_EVAL_EXTRA_BODY", raising=False)
    output = tmp_path / "run"
    with ThreadingHTTPServer(("127.0.0.1", 0), Stub) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            diagnostic.run(
                Namespace(
                    frozen=frozen,
                    bundle=bundle,
                    receipt_sha256=receipt_sha,
                    base_alias="base",
                    max_tokens=64,
                    output=output,
                    base_url=f"http://127.0.0.1:{server.server_port}/v1",
                )
            )
        finally:
            server.shutdown()
            worker.join()

    report = json.loads((output / "paired-report.json").read_bytes())
    assert len(requests) == 4 and all(body["max_tokens"] == 64 and "seed" not in body for body in requests)
    assert report["serving"]["checkpoint_receipt_sha256"] == receipt_sha
    assert report["paired_loss_causes"] == {"length_capped": 1, "unparsed": 1}
    assert report["jointly_parsed"]["cases"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
