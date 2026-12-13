import json
import shutil

import pytest

from projects.eeg.halo import served_release_eval
from projects.eeg.halo.release_eval import EVIDENCE, PROTOCOL_SHA256, ROOT

PLAN = json.loads((EVIDENCE / "replay-protocol.json").read_bytes())


def test_checkout_matches_locked_evaluator_and_detects_an_edit(tmp_path):
    # Fails when an evaluator source changes: review that the scoring path is untouched, then admit the new digest.
    assert served_release_eval.evaluator_sources_sha256(ROOT) in served_release_eval.ACCEPTED_EVALUATOR_SOURCES_SHA256
    copy = tmp_path / "checkout"
    for name in served_release_eval.EVALUATOR_SOURCES:
        source = ROOT / name
        (copy / name).parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, copy / name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copyfile(source, copy / name)
    served_release_eval.verify_evaluator_sources(copy)
    grader = copy / "projects/eeg/grading/replay.py"
    grader.write_text(grader.read_text() + "\n")
    with pytest.raises(ValueError, match="differ from the locked evaluator"):
        served_release_eval.verify_evaluator_sources(copy)


def test_stage_downloads_only_release_files_anonymously(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(served_release_eval, "snapshot_download", lambda repo, **kw: calls.append((repo, kw)))
    inputs = tmp_path / "inputs"
    served_release_eval.stage(inputs, ("owner/model", "a" * 40), ("owner/data", "b" * 40))
    assert [(repo, kw["repo_type"], kw["revision"]) for repo, kw in calls] == [
        ("owner/model", "model", "a" * 40),
        ("owner/data", "dataset", "b" * 40),
    ]
    assert all(kw["token"] is False and kw["local_dir"] == inputs for _, kw in calls)
    assert calls[1][1]["allow_patterns"] == ["cohort/*", "isolation.json"]
    assert (inputs / "protocol.json").read_bytes() == (EVIDENCE / "replay-protocol.json").read_bytes()


def test_server_command_keeps_the_locked_vllm_argv(tmp_path):
    command = served_release_eval.server_command(PLAN, tmp_path)
    launch = PLAN["server_argv"]
    separator = launch.index("--")
    image = launch[separator - 1]
    assert command[command.index(image) + 1 :] == launch[separator + 2 :]
    assert command[command.index("--entrypoint") + 1] == "vllm"
    mounts = [command[i + 1] for i, arg in enumerate(command) if arg == "-v"]
    assert mounts == [f"{tmp_path / f'seed-{seed}/serving'}:/adapter-{seed}:ro" for seed in (42, 43, 44)]


@pytest.mark.parametrize("server_url", [None, "http://127.0.0.1:8000/v1"])
def test_scores_each_adapter_with_its_paired_seed_through_node_score(tmp_path, monkeypatch, server_url):
    checked, scored = [], []
    monkeypatch.setattr(served_release_eval, "verify_inputs", lambda *a: ({"split": "blind_test"}, {}, {}))
    monkeypatch.setattr(served_release_eval, "verify_sealed_run", lambda args, *a: checked.append(vars(args).copy()))
    monkeypatch.setattr(served_release_eval, "run_score", lambda args, *a: scored.append(vars(args).copy()))
    served_release_eval.score(tmp_path, tmp_path / "cohort", PLAN, server_url)
    assert [(c["receipt_sha256"], c["sampling_seed"]) for c in checked] == [
        (rep["receipt_sha256"], rep["sampling_seed"]) for rep in PLAN["repetitions"]
    ]
    assert all(c["protocol_sha256"] == PROTOCOL_SHA256 and c["arm"] == "pair" for c in checked)
    assert all(c["evaluator_commit"] == PLAN["candidate_commit"] for c in checked)
    if server_url is None:
        assert scored == []
    else:
        assert [s["output_dir"] for s in scored] == [tmp_path / rep["archive"] for rep in PLAN["repetitions"]]
        assert all(s["base_url"] == server_url for s in scored)


def test_mount_cohort_refuses_an_occupied_path(tmp_path, monkeypatch):
    mount = tmp_path / "pilot"
    monkeypatch.setattr(served_release_eval, "COHORT_MOUNT", mount)
    cohort = tmp_path / "cohort"
    cohort.mkdir()
    assert served_release_eval.mount_cohort(cohort) == mount
    assert served_release_eval.mount_cohort(cohort).resolve() == cohort.resolve()
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(FileExistsError):
        served_release_eval.mount_cohort(other)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
