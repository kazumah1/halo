"""Mock-only tests for teacher episodes, verification replay, the job runner and SFT export."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import VerifierSpec
from projects.eeg.contracts.spectral_tools import SUBMISSION_TEXT_NUDGE
from projects.eeg.data.demonstrations import (
    contract_sha256,
    export_sft_rows,
    generate_demonstrations,
    run_teacher_episode,
    verify_trajectory,
)
from projects.eeg.data.export_contract import build_contract
from projects.eeg.data.teacher import RECEIPT_CLARIFICATION, AssistantTurn, TransientTeacherError, clarified_tools
from projects.eeg.halo import teacher_pilot
from projects.eeg.halo.teacher_receipt_probe import matched_probe_tasks

from . import _teacher_support as ts


@pytest.fixture(scope="module")
def collection(tmp_path_factory):
    root = tmp_path_factory.mktemp("col") / "col"
    manifest = ts.build_small_collection(root, include_blind=True)
    return root, manifest


@pytest.fixture(scope="module")
def contract():
    return ts.make_contract()


def _load(collection_root, task_id):
    root = Path(collection_root)
    case = load_public_case(root / "public", task_id)
    verifier = VerifierSpec.model_validate_json((root / "trusted" / "verifier" / f"{task_id}.json").read_text())
    return case, verifier


def _episode(collection_root, contract, teacher, task_id, tmp_path, attempt=0):
    case, verifier = _load(collection_root, task_id)
    traj = run_teacher_episode(Path(collection_root) / "public", case, contract, teacher, ts.REQUEST_TEMPLATE, attempt)
    path = tmp_path / f"traj-{task_id}-{attempt}-{id(traj)}.json"
    path.write_text(json.dumps(traj))
    return case, verifier, traj, path


def _train_tasks(collection):
    root, manifest = collection
    return [t["task_id"] for t in manifest["tasks"] if t["split"] == "train"]


def test_oracle_episode_verifies_and_grades(collection, contract, tmp_path):
    root, manifest = collection
    task_ids = _train_tasks(collection)
    assert task_ids
    outcomes = {}
    for i, task_id in enumerate(task_ids):
        teacher = ts.OracleMock(root)
        case, verifier, traj, path = _episode(root, contract, teacher, task_id, tmp_path)
        grade = verify_trajectory(case, verifier, path, Path(root) / "public", contract)
        row = next(t for t in manifest["tasks"] if t["task_id"] == task_id)
        outcomes.setdefault(row["intended_outcome"], []).append((task_id, grade.success, grade.reason))
        assert grade.success, f"{task_id} ({row['variant']}): {grade.reason}"
        assert traj["termination"] == "submitted"
        assert traj["tool_calls"] <= 8
    assert "answerable" in outcomes and any(k != "answerable" for k in outcomes)


def test_v1_teacher_replay_uses_v1_grading(collection, contract, tmp_path):
    root, _ = collection
    task_id = next(
        case.task_id
        for case, _ in (_load(root, task_id) for task_id in _train_tasks(collection))
        if not (case.bad_channels or case.bad_spans)
    )

    class AlternateFlagOracle(ts.OracleMock):
        def _verifier(self, task_id):
            verifier = super()._verifier(task_id)
            plan = verifier.required_plan
            adjusted = plan.model_copy(update={"apply_supplied_flags": not plan.apply_supplied_flags})
            return verifier.model_copy(update={"required_plan": adjusted})

    v1 = build_contract("v1")
    case, verifier, _, path = _episode(root, v1, AlternateFlagOracle(root), task_id, tmp_path)
    public_root = Path(root) / "public"
    assert verify_trajectory(case, verifier, path, public_root, v1).success
    assert verify_trajectory(case, verifier, path, public_root, contract).reason == "identity_mismatch"


def test_multi_call_turn_verifies(collection, contract, tmp_path):
    root, _ = collection

    class TwoCallOracle(ts.OracleMock):
        def complete(self, request):
            messages = request.messages
            if not any(m.get("role") == "tool" for m in messages):
                self.calls += 1
                case = load_public_case(self.root / "public", self._task_id(request))
                plan = self._verifier(case.task_id).required_plan
                return AssistantTurn(
                    content=None,
                    tool_calls=[
                        {
                            "id": "call_a",
                            "type": "function",
                            "function": {
                                "name": "inspect_recording",
                                "arguments": json.dumps({"recording_handle": case.recording_handle}),
                            },
                        },
                        {
                            "id": "call_b",
                            "type": "function",
                            "function": {
                                "name": "summarize_qc",
                                "arguments": json.dumps(
                                    {
                                        "recording_handle": case.recording_handle,
                                        "roi_profile": plan.roi_profile,
                                        "apply_supplied_flags": plan.apply_supplied_flags,
                                    }
                                ),
                            },
                        },
                    ],
                    prompt_tokens=10,
                    completion_tokens=10,
                    finish_reason="tool_calls",
                )
            return super().complete(request)

    task_id = _train_tasks(collection)[0]
    case, verifier, traj, path = _episode(root, contract, TwoCallOracle(root), task_id, tmp_path)
    grade = verify_trajectory(case, verifier, path, Path(root) / "public", contract)
    assert grade.success, grade.reason

    # reordering the two tool messages breaks the pairing
    data = json.loads(path.read_text())
    msgs = data["messages"]
    assert msgs[3]["name"] == "inspect_recording" and msgs[4]["name"] == "summarize_qc"
    msgs[3], msgs[4] = msgs[4], msgs[3]
    bad = tmp_path / "reordered.json"
    bad.write_text(json.dumps(data))
    grade = verify_trajectory(case, verifier, bad, Path(root) / "public", contract)
    assert grade.reason == "malformed_structure"


def test_structure_violations(collection, contract, tmp_path):
    root, _ = collection
    task_id = _train_tasks(collection)[0]
    case, verifier, traj, path = _episode(root, contract, ts.OracleMock(root), task_id, tmp_path)

    trailing = tmp_path / "trailing.json"
    d2 = json.loads(path.read_text())
    d2["messages"].append({"role": "assistant", "content": "done", "tool_calls": []})
    trailing.write_text(json.dumps(d2))
    assert verify_trajectory(case, verifier, trailing, Path(root) / "public", contract).reason == "malformed_structure"

    dup = tmp_path / "dup.json"
    d3 = json.loads(path.read_text())
    for m in d3["messages"]:
        for tc in m.get("tool_calls") or []:
            tc["id"] = "same"
    dup.write_text(json.dumps(d3))
    assert verify_trajectory(case, verifier, dup, Path(root) / "public", contract).reason == "malformed_structure"


def test_per_turn_usage_budget(collection, contract, tmp_path):
    root, _ = collection
    task_id = _train_tasks(collection)[0]
    case, verifier, traj, path = _episode(root, contract, ts.OracleMock(root), task_id, tmp_path)
    data = json.loads(path.read_text())
    data["turn_usage"][-1]["completion_tokens"] = contract.max_generated_tokens + 1
    data["usage"]["completion_tokens"] = 1  # aggregate disagrees; per-turn wins
    path.write_text(json.dumps(data))
    grade = verify_trajectory(case, verifier, path, Path(root) / "public", contract)
    assert not grade.success and grade.reason == "budget_exceeded"


def test_wrong_roi_fails_grade(collection, contract, tmp_path):
    root, _ = collection
    task_id = next(t for t in _train_tasks(collection) if _load(root, t)[1].required_plan.roi_profile == "posterior4")
    teacher = ts.OracleMock(root, roi_override="occipital2")
    case, verifier, traj, path = _episode(root, contract, teacher, task_id, tmp_path)
    grade = verify_trajectory(case, verifier, path, Path(root) / "public", contract)
    assert not grade.success


def test_text_finish_has_no_submission(collection, contract, tmp_path):
    root, _ = collection

    class TextTeacher:
        def complete(self, request):
            return AssistantTurn(content="I cannot compute this.", prompt_tokens=5, completion_tokens=5)

    task_id = _train_tasks(collection)[0]
    case, verifier, traj, path = _episode(root, contract, TextTeacher(), task_id, tmp_path)
    assert traj["termination"] == "text"
    grade = verify_trajectory(case, verifier, path, Path(root) / "public", contract)
    assert not grade.success and grade.reason == "no_submission"


def test_tool_budget_rejected(collection, contract, tmp_path):
    root, _ = collection

    class SpinTeacher:
        def __init__(self):
            self.case = None

        def complete(self, request):
            handle = request.messages[1]["content"].rsplit("Recording handle: ", 1)[1]
            return AssistantTurn(
                content=None,
                tool_calls=[
                    {
                        "id": "x",
                        "type": "function",
                        "function": {
                            "name": "inspect_recording",
                            "arguments": json.dumps({"recording_handle": handle}),
                        },
                    }
                ],
                completion_tokens=3,
            )

    task_id = _train_tasks(collection)[0]
    case, verifier, traj, path = _episode(root, contract, SpinTeacher(), task_id, tmp_path)
    assert traj["tool_calls"] >= 8
    grade = verify_trajectory(case, verifier, path, Path(root) / "public", contract)
    assert not grade.success


def test_forged_value_replay_mismatch(collection, contract, tmp_path):
    root, _ = collection
    task_id = next(
        t
        for t in _train_tasks(collection)
        if next(m for m in collection[1]["tasks"] if m["task_id"] == t)["intended_outcome"] == "answerable"
    )
    case, verifier, traj, path = _episode(root, contract, ts.OracleMock(root), task_id, tmp_path)
    data = json.loads(path.read_text())
    for m in data["messages"]:
        if m.get("name") == "compute_spectrum":
            payload = json.loads(m["content"])
            key = next(iter(payload["condition_values"]))
            payload["condition_values"][key] *= 2.0
            m["content"] = json.dumps(payload)
    path.write_text(json.dumps(data))
    grade = verify_trajectory(case, verifier, path, Path(root) / "public", contract)
    assert not grade.success
    assert grade.reason.startswith("replay_mismatch") or grade.reason == "invalid_result"


def test_edited_plan_argument_fails(collection, contract, tmp_path):
    root, _ = collection
    task_id = _train_tasks(collection)[0]
    case, verifier, traj, path = _episode(root, contract, ts.OracleMock(root), task_id, tmp_path)
    data = json.loads(path.read_text())
    for m in data["messages"]:
        for call in m.get("tool_calls") or []:
            if call["function"]["name"] == "commit_plan":
                args = json.loads(call["function"]["arguments"])
                args["plan"]["minimum_count"] = 999
                call["function"]["arguments"] = json.dumps(args)
    path.write_text(json.dumps(data))
    grade = verify_trajectory(case, verifier, path, Path(root) / "public", contract)
    assert not grade.success


def test_wrong_system_prompt_identity_mismatch(collection, contract, tmp_path):
    root, _ = collection
    task_id = _train_tasks(collection)[0]
    case, verifier, traj, path = _episode(root, contract, ts.OracleMock(root), task_id, tmp_path)
    data = json.loads(path.read_text())
    data["messages"][0]["content"] = "A different prompt"
    path.write_text(json.dumps(data))
    grade = verify_trajectory(case, verifier, path, Path(root) / "public", contract)
    assert not grade.success and grade.reason == "identity_mismatch"


def test_job_retry_and_acceptance(collection, contract, tmp_path):
    root, _ = collection
    task_ids = _train_tasks(collection)[:2]

    class FlakyOracle(ts.OracleMock):
        def complete(self, request):
            if request.seed == 0:
                return AssistantTurn(content="giving up", completion_tokens=2)
            return super().complete(request)

    job = tmp_path / "job"
    summary = generate_demonstrations(
        job,
        root,
        contract,
        FlakyOracle(root),
        ts.REQUEST_TEMPLATE,
        task_ids,
        max_attempts=3,
        sleep=lambda s: None,
    )
    assert set(summary["accepted"]) == set(task_ids)
    ledger = [json.loads(l) for l in (job / "ledger.jsonl").read_text().splitlines()]
    per_task = {t: [e["attempt"] for e in ledger if e["task_id"] == t] for t in task_ids}
    assert all(attempts == [0, 1] for attempts in per_task.values())


def test_transient_retries_not_attempts(collection, contract, tmp_path):
    root, _ = collection
    task_id = _train_tasks(collection)[0]
    sleeps = []

    class Flaky(ts.OracleMock):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.flakes = 2

        def complete(self, request):
            if self.flakes:
                self.flakes -= 1
                raise TransientTeacherError("HTTP 429")
            return super().complete(request)

    job = tmp_path / "job"
    summary = generate_demonstrations(
        job,
        root,
        contract,
        Flaky(root),
        ts.REQUEST_TEMPLATE,
        [task_id],
        max_attempts=2,
        transient_retries=4,
        sleep=sleeps.append,
    )
    assert summary["accepted"] == [task_id]
    assert sleeps == [1.0, 2.0]
    ledger = [json.loads(l) for l in (job / "ledger.jsonl").read_text().splitlines()]
    assert [e["attempt"] for e in ledger] == [0]


def test_resume_skips_finished_and_uses_cache(collection, contract, tmp_path):
    root, _ = collection
    task_ids = _train_tasks(collection)[:4]

    class CrashOracle(ts.OracleMock):
        def complete(self, request):
            if self.calls > 7:  # mid-episode of the second task
                raise RuntimeError("simulated crash")
            return super().complete(request)

    job = tmp_path / "job"
    with pytest.raises(RuntimeError):
        generate_demonstrations(
            job,
            root,
            contract,
            CrashOracle(root),
            ts.REQUEST_TEMPLATE,
            task_ids,
            max_attempts=2,
            sleep=lambda s: None,
        )
    fresh = ts.OracleMock(root)
    summary = generate_demonstrations(
        job,
        root,
        contract,
        fresh,
        ts.REQUEST_TEMPLATE,
        task_ids,
        max_attempts=2,
        sleep=lambda s: None,
    )
    assert set(summary["accepted"]) == set(task_ids)
    # the interrupted episode's completed requests came back from cache
    assert summary["cache"]["hits"] > 0
    with pytest.raises(ValueError):
        generate_demonstrations(
            job,
            root,
            contract,
            ts.OracleMock(root),
            ts.REQUEST_TEMPLATE,
            task_ids[:2],
            max_attempts=2,
            sleep=lambda s: None,
        )


def test_split_guard(collection, contract, tmp_path):
    root, manifest = collection
    task_ids = _train_tasks(collection)[:1]
    dev_ids = [t["task_id"] for t in manifest["tasks"] if t["split"] == "development"]
    if dev_ids:
        with pytest.raises(ValueError, match="development"):
            generate_demonstrations(
                tmp_path / "j1",
                root,
                contract,
                ts.OracleMock(root),
                ts.REQUEST_TEMPLATE,
                dev_ids[:1],
                max_attempts=1,
                sleep=lambda s: None,
            )
        ratio = [t["task_id"] for t in manifest["tasks"] if t["goal_family"] == "ratio_wording"]
        if ratio:
            with pytest.raises(ValueError, match="held-out|development"):
                generate_demonstrations(
                    tmp_path / "j2",
                    root,
                    contract,
                    ts.OracleMock(root),
                    ts.REQUEST_TEMPLATE,
                    ratio[:1],
                    max_attempts=1,
                    allow_development=True,
                    sleep=lambda s: None,
                )
    # blind task: plant provenance
    blind_id = task_ids[0] + "-blind"
    prov_dir = Path(root) / "private" / "provenance"
    source = json.loads((prov_dir / f"{task_ids[0]}.json").read_text())
    source["case_spec"]["split"] = "blind_test"
    source["case_spec"]["task_id"] = blind_id
    (prov_dir / f"{blind_id}.json").write_text(json.dumps(source))
    mani = json.loads((Path(root) / "private" / "manifest.json").read_text())
    mani["tasks"].append(
        {**next(t for t in mani["tasks"] if t["task_id"] == task_ids[0]), "task_id": blind_id, "split": "blind_test"}
    )
    (Path(root) / "private" / "manifest.json").write_text(json.dumps(mani))
    with pytest.raises(ValueError, match="blind"):
        generate_demonstrations(
            tmp_path / "j3",
            root,
            contract,
            ts.OracleMock(root),
            ts.REQUEST_TEMPLATE,
            [blind_id],
            max_attempts=1,
            sleep=lambda s: None,
        )
    # missing provenance
    with pytest.raises(ValueError, match="provenance"):
        generate_demonstrations(
            tmp_path / "j4",
            root,
            contract,
            ts.OracleMock(root),
            ts.REQUEST_TEMPLATE,
            ["t-nonexistent"],
            max_attempts=1,
            sleep=lambda s: None,
        )
    # held-out goal family on a train-split task
    heldout_id = task_ids[0] + "-heldout"
    source = json.loads((prov_dir / f"{task_ids[0]}.json").read_text())
    source["case_spec"]["task_id"] = heldout_id
    (prov_dir / f"{heldout_id}.json").write_text(json.dumps(source))
    mani = json.loads((Path(root) / "private" / "manifest.json").read_text())
    mani["tasks"].append(
        {
            **next(t for t in mani["tasks"] if t["task_id"] == task_ids[0]),
            "task_id": heldout_id,
            "goal_family": "channel_explicit",
        }
    )
    (Path(root) / "private" / "manifest.json").write_text(json.dumps(mani))
    with pytest.raises(ValueError, match="held-out"):
        generate_demonstrations(
            tmp_path / "j5",
            root,
            contract,
            ts.OracleMock(root),
            ts.REQUEST_TEMPLATE,
            [heldout_id],
            max_attempts=1,
            sleep=lambda s: None,
        )


def test_erp_family_rejected(collection, contract, tmp_path):
    root, _ = collection
    task_id = _train_tasks(collection)[0]
    case = load_public_case(Path(root) / "public", task_id)
    erp_contract = contract.model_copy(update={"family": "erp_mean_contrast"})
    with pytest.raises(ValueError, match="alpha_compare"):
        run_teacher_episode(Path(root) / "public", case, erp_contract, ts.OracleMock(root), ts.REQUEST_TEMPLATE, 0)


def test_export_sft_rows(collection, contract, tmp_path):
    root, manifest = collection
    job = tmp_path / "job"
    train_ids = _train_tasks(collection)
    dev_ids = [t["task_id"] for t in manifest["tasks"] if t["split"] == "development"]
    picked = train_ids + dev_ids[:1]
    generate_demonstrations(
        job,
        root,
        contract,
        ts.OracleMock(root),
        ts.REQUEST_TEMPLATE,
        picked,
        max_attempts=2,
        allow_development=True,
        sleep=lambda s: None,
    )
    paths = sorted(job.glob("trajectories/*/a*.json"))
    out = tmp_path / "sft"
    counts = export_sft_rows(paths, out, root, contract)
    assert counts["train"] >= 1
    rows = [json.loads(l) for l in (out / "train.jsonl").read_text().splitlines()]
    row = rows[0]
    assert set(row) == {"messages", "tools"}
    assert row["tools"] == contract.tools
    roles = [m["role"] for m in row["messages"]]
    assert roles[:2] == ["system", "user"]
    for m in row["messages"]:
        if m["role"] == "assistant":
            for tc in m.get("tool_calls") or []:
                assert isinstance(tc["function"]["arguments"], str)
                json.loads(tc["function"]["arguments"])
        if m["role"] == "tool":
            assert m["tool_call_id"] and m["name"]
    mani = json.loads((out / "manifest.json").read_text())
    assert mani["rows"]["train"]["count"] == counts["train"]
    if counts.get("test"):
        assert mani["rows"]["test"]["count"] == counts["test"]
    # tampered trajectory is excluded with a reason
    forged = tmp_path / "forged.json"
    data = json.loads(paths[0].read_text())
    data["messages"][0]["content"] = "tampered"
    forged.write_text(json.dumps(data))
    counts2 = export_sft_rows(paths + [forged], tmp_path / "sft2", root, contract)
    mani2 = json.loads((tmp_path / "sft2" / "manifest.json").read_text())
    assert counts2["train"] == counts["train"]
    assert any(k.startswith("verify:identity_mismatch") for k in mani2["rejected"])


V4_CONTRACT_SHA256 = "94141fdcfbd6649e4e8ac6f6203c5592614d65a343c063a131428521bb12b077"


@pytest.fixture(scope="module")
def contract_v4():
    return ts.make_contract("v4")


def _pick_task(collection, pred, description):
    root, _ = collection
    for task_id in _train_tasks(collection):
        case, _ = _load(root, task_id)
        if pred(case):
            return case.task_id
    pytest.skip(f"no train task matching {description}")


def _v4_episode(collection_root, teacher, task_id, tmp_path, attempt=0):
    contract = ts.make_contract("v4")
    return _episode(collection_root, contract, teacher, task_id, tmp_path, attempt)


def _v4_verify(collection_root, task_id, path):
    case, verifier = _load(collection_root, task_id)
    return verify_trajectory(case, verifier, path, Path(collection_root) / "public", ts.make_contract("v4"))


def test_v4_contract_sha_matches_codex_record(contract_v4):
    assert contract_sha256(contract_v4) == V4_CONTRACT_SHA256


def test_receipt_probe_conditions_teacher_without_changing_frozen_student_contract(collection, contract_v4, tmp_path):
    root, _ = collection
    task_id = _train_tasks(collection)[0]
    case, verifier = _load(root, task_id)
    tools = clarified_tools(contract_v4.tools)
    teacher = ts.OracleMock(root, contract_version="v4")

    class ObservingTeacher:
        def complete(self, request):
            assert request.tools == tools
            return teacher.complete(request)

    traj = run_teacher_episode(
        root / "public", case, contract_v4, ObservingTeacher(), ts.REQUEST_TEMPLATE | {"teacher_tools": tools}, 0
    )
    path = tmp_path / "receipt-probe.json"
    path.write_text(json.dumps(traj))
    assert verify_trajectory(case, verifier, path, root / "public", contract_v4).success
    assert RECEIPT_CLARIFICATION in json.dumps(tools)
    assert RECEIPT_CLARIFICATION not in json.dumps(contract_v4.tools)
    assert contract_sha256(contract_v4) == V4_CONTRACT_SHA256
    assert len(traj["teacher"]["tool_schema_sha256"]) == 64
    export = tmp_path / "fixture-export"
    assert export_sft_rows([path], export, root, contract_v4)["train"] == 1
    assert json.loads((export / "train.jsonl").read_text())["tools"] == contract_v4.tools
    policy = teacher_pilot.PilotEligibility({task_id: {"outcome": "answerable"}}, require_tool_only=True)
    assistant = next(message for message in traj["messages"] if message["role"] == "assistant")
    assistant["content"] = "The additional receipt instruction says to use this ID."
    assert policy.rejection(case, traj) == "assistant_prose"


def test_receipt_probe_follows_the_exact_original_task_sequence(tmp_path):
    ledger = tmp_path / "pilot-ledger.jsonl"
    outcomes = ["answerable", "insufficient_clean_windows"] * 3
    tasks = [{"task_id": f"fixture-{i}", "outcome": outcome} for i, outcome in enumerate(outcomes)]
    ledger.write_text("".join(json.dumps({"task_id": task["task_id"]}) + "\n" for task in tasks for _ in range(2)))
    digest = sha256(ledger.read_bytes()).hexdigest()
    assert list(matched_probe_tasks({"tasks": list(reversed(tasks))}, ledger, digest)) == [
        task["task_id"] for task in tasks
    ]
    ledger.write_text(ledger.read_text() + "\n")
    with pytest.raises(ValueError, match="locked pilot evidence"):
        matched_probe_tasks({"tasks": tasks}, ledger, digest)


def test_v4_oracle_episodes_verify_and_grade(collection, contract_v4, tmp_path):
    root, manifest = collection
    for task_id in _train_tasks(collection):
        teacher = ts.OracleMock(root, contract_version="v4")
        case, verifier, traj, path = _episode(root, contract_v4, teacher, task_id, tmp_path)
        grade = verify_trajectory(case, verifier, path, Path(root) / "public", contract_v4)
        row = next(t for t in manifest["tasks"] if t["task_id"] == task_id)
        assert grade.success, f"{task_id} ({row['variant']}): {grade.reason}"
        assert traj["termination"] == "submitted"
        assert not traj["nudged"]


def test_v4_seconds_read_as_windows_fails(collection, tmp_path):
    root, _ = collection
    task_id = _pick_task(
        collection,
        lambda case: ts.parse_minimum_literal(case.goal) == {"amount": 20, "unit": "seconds"},
        "a 20-second minimum goal",
    )
    teacher = ts.OracleMock(root, contract_version="v4", minimum_override={"amount": 20, "unit": "windows"})
    _, _, _, path = _v4_episode(root, teacher, task_id, tmp_path)
    grade = _v4_verify(root, task_id, path)
    assert not grade.success
    assert grade.reason


def test_v4_windows_read_as_seconds_fails(collection, tmp_path):
    root, _ = collection
    task_id = _pick_task(
        collection,
        lambda case: (
            ts.parse_minimum_literal(case.goal)["unit"] == "windows"
            and ts.parse_minimum_literal(case.goal)["amount"] == 10
        ),
        "a 10-window minimum goal",
    )
    teacher = ts.OracleMock(root, contract_version="v4", minimum_override={"amount": 10, "unit": "seconds"})
    _, _, _, path = _v4_episode(root, teacher, task_id, tmp_path)
    grade = _v4_verify(root, task_id, path)
    assert not grade.success
    assert grade.reason


def test_v4_ten_windows_committed_as_twenty_fails(collection, tmp_path):
    root, _ = collection
    task_id = _pick_task(
        collection,
        lambda case: ts.parse_minimum_literal(case.goal) == {"amount": 10, "unit": "windows"},
        "a 10-window goal",
    )
    teacher = ts.OracleMock(root, contract_version="v4", minimum_override={"amount": 20, "unit": "windows"})
    _, _, _, path = _v4_episode(root, teacher, task_id, tmp_path)
    grade = _v4_verify(root, task_id, path)
    assert not grade.success
    assert grade.reason


def _strip_submission_fields(submission):
    keep = {"task_id", "plan_id", "status", "condition_labels", "abstention_reason", "receipt_id"}
    return {key: value for key, value in submission.items() if key in keep}


def test_v4_incomplete_qc_abstention_repeated_is_rejected(collection, tmp_path):
    root, manifest = collection
    qc_reasons = {"insufficient_metadata", "insufficient_roi_channels"}
    task_id = _pick_task(
        collection,
        lambda case: (
            _load(root, case.task_id)[1].required_plan
            and next(t for t in manifest["tasks"] if t["task_id"] == case.task_id)["intended_outcome"] in qc_reasons
        ),
        "a QC-abstention task",
    )
    teacher = ts.OracleMock(root, contract_version="v4", submit_mutate=_strip_submission_fields)
    _, _, traj, path = _v4_episode(root, teacher, task_id, tmp_path)
    # the identical refusal is repeated once before giving up
    submit_results = [m for m in traj["messages"] if m.get("role") == "tool" and m.get("name") == "submit_result"]
    assert len(submit_results) == 2
    assert all((m["content"] or "").startswith("Error:") for m in submit_results)
    grade = _v4_verify(root, task_id, path)
    assert not grade.success
    assert grade.reason


def test_v4_measured_abstention_with_null_plan_id_is_rejected(collection, tmp_path):
    root, manifest = collection
    task_id = _pick_task(
        collection,
        lambda case: (
            next(t for t in manifest["tasks"] if t["task_id"] == case.task_id)["intended_outcome"]
            in {"insufficient_clean_windows", "unresolvable_band_power"}
        ),
        "a measured-abstention task",
    )
    teacher = ts.OracleMock(root, contract_version="v4", submit_mutate=lambda s: s | {"plan_id": None})
    _, _, _, path = _v4_episode(root, teacher, task_id, tmp_path)
    grade = _v4_verify(root, task_id, path)
    assert not grade.success
    assert grade.reason


def test_v4_reversed_condition_labels_fail(collection, tmp_path):
    root, manifest = collection
    task_id = _pick_task(
        collection,
        lambda case: (
            next(t for t in manifest["tasks"] if t["task_id"] == case.task_id)["intended_outcome"] == "answerable"
        ),
        "an answerable task",
    )
    teacher = ts.OracleMock(
        root,
        contract_version="v4",
        submit_mutate=lambda s: s | {"condition_labels": list(reversed(s["condition_labels"]))},
    )
    _, _, _, path = _v4_episode(root, teacher, task_id, tmp_path)
    grade = _v4_verify(root, task_id, path)
    assert not grade.success
    assert grade.reason


def test_v4_text_reply_nudge_then_submission(collection, contract_v4, tmp_path):
    root, manifest = collection
    task_id = _train_tasks(collection)[0]
    teacher = ts.OracleMock(root, contract_version="v4", text_first=True)
    case, verifier, traj, path = _episode(root, contract_v4, teacher, task_id, tmp_path)
    grade = verify_trajectory(case, verifier, path, Path(root) / "public", contract_v4)
    assert grade.success, grade.reason
    assert traj["termination"] == "submitted"
    assert traj["nudged"]
    nudges = [m for m in traj["messages"] if m.get("role") == "user"]
    assert len(nudges) == 2  # request + exactly one nudge
    # excluded from export by default, included on explicit request
    out = tmp_path / "sft-nudge"
    counts = export_sft_rows([path], out, root, contract_v4)
    mani = json.loads((out / "manifest.json").read_text())
    assert counts["train"] == 0
    assert mani["rejected"] == {"nudged": 1}
    counts = export_sft_rows([path], tmp_path / "sft-nudge-inc", root, contract_v4, include_nudged=True)
    assert counts["train"] == 1


@pytest.mark.parametrize("reason", ["nudged", "incorrect_literal_minimum"])
def test_pilot_retries_only_ineligible_replay_on_resume(collection, contract_v4, tmp_path, monkeypatch, reason):
    root, manifest = collection
    task_id = _pick_task(
        collection,
        lambda case: ts.parse_minimum_literal(case.goal) == {"amount": 20, "unit": "seconds"},
        "a 20-second minimum goal",
    )
    row = next(row for row in manifest["tasks"] if row["task_id"] == task_id)
    selected = {task_id: row | {"outcome": row["intended_outcome"], "count_boundary": False}}
    monkeypatch.setattr(teacher_pilot, "MINIMUM_COVERAGE", {"train": 1})
    policy = teacher_pilot.PilotEligibility(selected)
    first = ts.OracleMock(
        root,
        contract_version="v4",
        text_first=reason == "nudged",
        minimum_override={"amount": 10, "unit": "windows"} if reason == "incorrect_literal_minimum" else None,
    )

    class InterruptSecondAttempt:
        def complete(self, request):
            if request.seed == 1:
                raise RuntimeError("simulated interruption before retry")
            return first.complete(request)

    job = tmp_path / "policy-resume"
    with pytest.raises(RuntimeError, match="simulated interruption"):
        generate_demonstrations(
            job,
            root,
            contract_v4,
            InterruptSecondAttempt(),
            ts.REQUEST_TEMPLATE,
            [task_id],
            2,
            policy=policy,
        )
    good = ts.OracleMock(root, contract_version="v4")
    summary = generate_demonstrations(job, root, contract_v4, good, ts.REQUEST_TEMPLATE, [task_id], 2, policy=policy)
    assert summary["attempts"] == 2
    assert summary["replay_accepted"] == summary["accepted"] == [task_id]
    assert summary["policy_rejections"] == [{"task_id": task_id, "attempt": 0, "reason": reason}]
    assert summary["accepted_trajectories"][task_id]["attempt"] == 1


def test_pilot_stops_before_more_requests_when_pair_gate_is_unattainable(
    collection, contract_v4, tmp_path, monkeypatch
):
    root, _ = collection
    first, second, extra = _train_tasks(collection)[:3]
    selected = {
        first: {"outcome": "answerable", "lineage_id": "pair", "count_boundary": True},
        second: {"outcome": "insufficient_clean_windows", "lineage_id": "pair", "count_boundary": True},
        extra: {"outcome": "insufficient_roi_channels", "lineage_id": "qc", "count_boundary": False},
    }
    monkeypatch.setattr(teacher_pilot, "MINIMUM_COVERAGE", {"train": 2, "complete_count_boundary_pairs": 1})

    class TextOnly:
        requests = 0

        def complete(self, request):
            self.requests += 1
            return AssistantTurn(content="giving up", completion_tokens=2)

    teacher = TextOnly()
    monkeypatch.setattr(teacher_pilot, "OpenAICompatibleTeacher", lambda *args, **kwargs: teacher)
    kwargs = {
        "collection": root,
        "selection": {"tasks": [row | {"task_id": task_id} for task_id, row in selected.items()]},
        "job_dir": tmp_path / "policy-stop",
        "export": tmp_path / "policy-export",
        "job_id": "1" * 24,
        "authorized_credits": 1.0,
    }
    report = teacher_pilot.run_teacher_pilot(**kwargs)
    assert teacher.requests == 4
    assert report["early_stop"] == "unattainable:complete_count_boundary_pairs"
    assert report["unattempted"] == sorted([second, extra])
    assert report["exported"] == {"train": 0, "test": 0}
    assert not report["usable_for_pilot"]
    assert teacher_pilot.run_teacher_pilot(**kwargs) == report
    assert teacher.requests == 4


def test_v4_nudge_out_of_position_is_malformed(collection, contract_v4, tmp_path):
    root, _ = collection
    task_id = _train_tasks(collection)[0]
    teacher = ts.OracleMock(root, contract_version="v4", text_first=True)
    _, _, traj, path = _episode(root, contract_v4, teacher, task_id, tmp_path)
    # move the nudge before the assistant text turn
    messages = traj["messages"]
    nudge_index = next(
        i for i, m in enumerate(messages) if m.get("role") == "user" and m["content"] == SUBMISSION_TEXT_NUDGE
    )
    messages.insert(2, messages.pop(nudge_index))
    path.write_text(json.dumps(traj))
    grade = _v4_verify(root, task_id, path)
    assert not grade.success
    assert grade.reason == "malformed_structure"


def test_v3_nudge_accepted_but_v0_trajectory_nudge_is_malformed(collection, contract, tmp_path):
    root, _ = collection
    task_id = _train_tasks(collection)[0]
    teacher = ts.OracleMock(root, contract_version="v3", text_first=True)
    v3 = ts.make_contract("v3")
    case, verifier, traj, path = _episode(root, v3, teacher, task_id, tmp_path)
    grade = verify_trajectory(case, verifier, path, Path(root) / "public", v3)
    assert grade.success, grade.reason
    # a nudge in a v0 trajectory is malformed
    teacher = ts.OracleMock(root, text_first=True)
    case, verifier, traj, path = _episode(root, contract, teacher, task_id, tmp_path)
    assert traj["termination"] == "text"
    grade = verify_trajectory(case, verifier, path, Path(root) / "public", contract)
    assert not grade.success


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
