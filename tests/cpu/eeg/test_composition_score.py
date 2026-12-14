"""Synthetic archive controls for held versus familiar plan scoring."""

import json

import pytest

from projects.eeg.contracts.records import AnalysisPlan, VerifierSpec
from projects.eeg.transfer_study import composition_score as cs

EVEN, ODD = "e" * 64, "d" * 64


def _plan(code):
    return AnalysisPlan(
        protocol_id="alpha_welch_v0",
        roi_profile=cs.parity.ROIS[code >> 3],
        contrast=cs.parity.DIRECTIONS[int(bool(code & 4))],
        condition_map={"1": "eyes_closed", "2": "eyes_open"},
        apply_supplied_flags=bool(code & 2),
        minimum_count=20 if code & 1 else 10,
    )


def test_uncommitted_and_missing_episode(tmp_path):
    task = {"plan": _plan(0), "expected": None}
    verifier = VerifierSpec(task_id="t", input_digest="a" * 64, registry_version="eeg_v0", required_plan=task["plan"])
    row = {
        "id": "t",
        "success": False,
        "truncated": False,
        "info": {"eeg_contract_version": "v4"},
        "messages": [
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": "Require 20 seconds of clean EEG."},
            {"role": "assistant", "content": "Sorry."},
        ],
    }
    item = {"verifier_spec": verifier.model_dump_json()}
    result = cs._episode(tmp_path, item, task, row)
    assert result["no_accepted_plan"] and not result["correct_plan_committed"] and not result["native"]
    with pytest.raises(ValueError, match="Infrastructure"):
        cs._episode(tmp_path, item, task, {**row, "error": "timeout"})


@pytest.fixture
def fixture_panel(tmp_path, monkeypatch):
    tasks, pairs, folds = {}, [], {}
    for i in range(16):
        pair = [f"{i}/a", f"{i}/b"]
        pairs.append({"lineage": str(i), "tasks": pair})
        for t, code in zip(pair, (i, i ^ 4), strict=True):
            tasks[t] = {"plan": _plan(code)}
            folds[t] = code.bit_count() % 2
    (tmp_path / "parity.json").write_text(json.dumps(folds))
    monkeypatch.setattr(cs.composition, "prepare", lambda root: (root, {}, {}, b"", tasks, tasks, pairs))
    failures = {}

    def validate(folder, arm, seed, receipt, *args):
        model = folder.name
        assert folder.parent.name == str(seed)
        assert arm == ("checklist" if model == "base" else "trained_checklist")
        assert receipt == (ODD if model == "odd" else EVEN)
        rows = []
        # Both fits always solve familiar requests. Only even solves held requests, and only for seed 1042.
        for t, fold in folds.items():
            solved = model == ("odd" if fold else "even") or (model == "even" and seed == 1042)
            rows.append(
                {
                    "id": t,
                    "native": solved,
                    "correct_plan_committed": solved,
                    "verbatim_direct": model == "base" or solved,
                    "verbatim_fallback": model == "base" or solved,
                    "correct_decision_reached": solved,
                }
            )
        if model == "odd":
            rows.reverse()
            if failures.get("duplicate"):
                rows[0] = rows[1]
        return {"changed": bool(failures.get("settings") and model == "even")}, rows, {}

    monkeypatch.setattr(cs.report, "validate_arm", validate)
    monkeypatch.setattr(cs, "_episode", lambda public, item, task, row: {k: v for k, v in row.items() if k != "id"})
    return failures


def test_cross_fit_matches_ids_and_clusters(tmp_path, fixture_panel):
    result = cs.assess(tmp_path, tmp_path, EVEN, ODD)
    assert all(v["n"] == 96 for v in result["episodes"].values())
    assert result["episodes"]["held"]["native"] == 16
    assert result["episodes"]["familiar"]["native"] == 96
    assert result["episodes"]["base"]["native"] == 0
    assert [v["held"]["native"] for v in result["by_seed"].values()] == [16, 0, 0]
    assert result["by_model"]["even"]["pairs"]["native"] == 16
    assert result["by_model"]["odd"]["pairs"]["native"] == 0
    assert result["by_model"]["even"]["held"]["n"] == 48
    assert result["by_model"]["odd"]["familiar"]["native"] == 48
    assert result["contrasts"]["held_minus_base"]["lineages"] == 16
    assert result["contrasts"]["held_minus_base"]["lineage_bootstrap_interval"] == pytest.approx([1 / 6, 1 / 6])
    for key in ("held_minus_familiar", "held_minus_base_verbatim_direct"):
        assert result["contrasts"][key]["mean_difference"] == pytest.approx(-5 / 6)


@pytest.mark.parametrize("failure", ["duplicate", "settings", "parity", "receipt"])
def test_reject_unpaired(tmp_path, fixture_panel, failure):
    fixture_panel[failure] = True
    if failure == "parity":
        (tmp_path / "parity.json").write_text("{}")
    with pytest.raises(ValueError, match="Unmatched|Parity|distinct"):
        cs.assess(tmp_path, tmp_path, EVEN, EVEN if failure == "receipt" else ODD)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
