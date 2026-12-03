import pytest

from projects.eeg.halo.compare import compare_pilot


def _inputs():
    freeze = {
        "cases": 3,
        "dataset_sha256": "one",
        "inputs": [
            {"task_id": "a", "signal_sha256": "x"},
            {"task_id": "b", "signal_sha256": "y"},
            {"task_id": "c", "signal_sha256": "z"},
        ],
    }
    scripted = {
        "dataset_sha256": "one",
        "results": [
            {"task_id": "a", "input_digest": "x", "success": True, "tool_attempts": 5, "reason": "accepted"},
            {"task_id": "b", "input_digest": "y", "success": False, "tool_attempts": 1, "reason": "unrecognized_roi"},
            {"task_id": "c", "input_digest": "z", "success": True, "tool_attempts": 3, "reason": "accepted"},
        ],
    }
    base = [
        {"id": "c", "samples": [{"success": None, "generation_error": "server unavailable"}]},
        {"id": "b", "samples": [{"success": True}]},
        {
            "id": "a",
            "samples": [
                {
                    "success": False,
                    "trajectory": {
                        "truncated": True,
                        "info": {"eeg_tool_attempts": 8, "eeg_grade_reason": "missing_submission_or_evidence"},
                    },
                }
            ],
        },
    ]
    return freeze, scripted, base


def test_paired_comparison_reports_unscored_rows_separately():
    report = compare_pilot(*_inputs())
    assert report["attempted_pairs"] == 3
    assert report["scored_pairs"] == 2
    assert report["outcomes"] == {"base_only": 1, "scripted_only": 1, "both_solved": 0, "neither_solved": 0}
    assert report["base_generation_errors"] == 1
    assert report["base_failures"] == {"tool_budget": 1}


@pytest.mark.parametrize(
    "mutation", ["repeated_base", "missing_base", "wrong_signal", "wrong_dataset", "wrong_contract"]
)
def test_paired_comparison_refuses_input_mismatch(mutation):
    freeze, scripted, base = _inputs()
    if mutation == "repeated_base":
        base.append(base[0])
    elif mutation == "missing_base":
        base.pop()
    elif mutation == "wrong_signal":
        scripted["results"][0]["input_digest"] = "different"
    elif mutation == "wrong_contract":
        scripted["contract_version"] = "v1"
    else:
        scripted["dataset_sha256"] = "different"
    with pytest.raises(ValueError):
        compare_pilot(freeze, scripted, base)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
