import json
import shutil
import sys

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
    assert command[command.index("--publish") + 1] == "127.0.0.1:8000:8000"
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
    monkeypatch.setattr(served_release_eval, "COHORT_MOUNT", tmp_path / "pilot")
    monkeypatch.setattr(served_release_eval, "verify_pilot_adapter", lambda *args: {})
    for rep in PLAN["repetitions"]:
        (tmp_path / rep["bundle"]).mkdir(parents=True)
    monkeypatch.setattr(served_release_eval, "verify_inputs", lambda *a: ({"split": "blind_test"}, {}, {}))
    monkeypatch.setattr(served_release_eval, "verify_sealed_run", lambda args, *a: checked.append(vars(args).copy()))
    monkeypatch.setattr(served_release_eval, "run_score", lambda args, *a: scored.append(vars(args).copy()))
    served_release_eval.score(tmp_path, tmp_path / "cohort", PLAN, server_url)
    assert [(c["receipt_sha256"], c["sampling_seed"]) for c in checked] == [
        (rep["receipt_sha256"], rep["sampling_seed"]) for rep in PLAN["repetitions"]
    ]
    assert all(c["cohort"] == served_release_eval.COHORT_MOUNT for c in checked)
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
    other = tmp_path / "other"
    other.mkdir()
    with served_release_eval.mount_cohort(cohort) as alias:
        assert alias == mount and alias.resolve() == cohort
        with served_release_eval.mount_cohort(cohort) as same:
            assert same == mount
        assert mount.is_symlink()
        with pytest.raises(FileExistsError), served_release_eval.mount_cohort(other):
            pytest.fail("Unexpectedly reused the wrong cohort")
    assert not mount.is_symlink()
    with pytest.raises(RuntimeError, match="interrupted"), served_release_eval.mount_cohort(other):
        raise RuntimeError("interrupted")
    assert not mount.is_symlink()


def test_checks_real_bundle_and_uses_alias_only_for_native_scoring(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    cohort = inputs / "cohort"
    cohort.mkdir(parents=True)
    mount = tmp_path / "pilot"
    monkeypatch.setattr(served_release_eval, "COHORT_MOUNT", mount)
    shutil.copyfile(EVIDENCE / "replay-protocol.json", inputs / "protocol.json")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "served_release_eval",
            "--scratch",
            str(tmp_path),
            "--model",
            "x/y@" + "a" * 40,
            "--evaluation",
            "x/z@" + "b" * 40,
            "--server-url",
            "http://127.0.0.1:8000/v1",
        ],
    )
    verified, scored = [], []
    for rep in PLAN["repetitions"]:
        (inputs / rep["bundle"]).mkdir(parents=True)
    monkeypatch.setattr(served_release_eval, "verify_pilot_adapter", lambda *args: {})

    def verify(path, *args):
        assert path == cohort and not path.is_symlink()
        verified.append(path)
        return {}, {}, {}

    def score(args, *rest):
        assert args.cohort == mount and mount.resolve() == cohort
        card = next(v for v in PLAN["server_argv"] if v.startswith("eeg-sft-" + args.receipt_sha256 + "="))
        assert args.bundle.is_dir()
        assert "/" + (args.bundle / "adapter").relative_to(tmp_path).as_posix() == card.split("=")[1]
        scored.append(args.sampling_seed)

    monkeypatch.setattr(served_release_eval, "verify_repeated_inputs", verify)
    monkeypatch.setattr(served_release_eval, "verify_inputs", verify)
    monkeypatch.setattr(served_release_eval, "verify_sealed_run", lambda *args: {})
    monkeypatch.setattr(served_release_eval, "run_score", score)
    monkeypatch.setattr(served_release_eval, "compare_repeated", lambda *args: verify(*args) and {})
    monkeypatch.setattr(served_release_eval, "summarize", lambda report: {})
    served_release_eval.main()
    assert len(verified) == 5
    assert scored == [1042, 1043, 1044]
    assert not mount.is_symlink()


def test_serving_bundle_cleans_its_copy_and_preserves_existing_paths(tmp_path, monkeypatch):
    source, destination = tmp_path / "verified", tmp_path / "adapter-42"
    source.mkdir()
    (source / "receipt").write_text("right")

    def verify(path, expected):
        if (path / "receipt").read_text() != expected:
            raise ValueError("receipt mismatch")

    monkeypatch.setattr(served_release_eval, "verify_pilot_adapter", verify)
    with pytest.raises(RuntimeError), served_release_eval.serving_bundle(source, destination, "right"):
        raise RuntimeError("interrupted")
    assert not destination.exists()
    destination.mkdir()
    (destination / "receipt").write_text("wrong")
    with pytest.raises(ValueError, match="mismatch"), served_release_eval.serving_bundle(source, destination, "right"):
        pytest.fail("used an unverified existing adapter")
    assert (destination / "receipt").read_text() == "wrong"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
