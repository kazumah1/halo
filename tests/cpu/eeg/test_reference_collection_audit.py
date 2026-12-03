"""The collection audit finds planted leaks, split crossings, reused noise and missing held-out phrasings."""

import json
from dataclasses import replace

import pytest

from projects.eeg.evaluation.analytic import build_alpha_recording
from projects.eeg.evaluation.cases import write_public_case
from projects.eeg.evaluation.collection_audit import build_report, resolve_goal_template

GOAL = "Measure posterior alpha power and report the contrast for eyes-closed relative to eyes-open."
OTHER_GOAL = "Using occipital sensors, compare eyes-open relative to eyes-closed alpha power."


def _write(root, task_id, split, lineage, seed, rec, goal):
    write_public_case(root / "public", task_id, rec, "alpha_compare", goal)
    provenance = {
        "case_spec": {"seed": seed, "lineage_id": lineage, "split": split, "parameters": {"alpha_uv": 7.123456}},
        "generator_version": "gen_test_v0",
        "injected_defects": {"kind": "clean"},
    }
    (root / "private" / "provenance").mkdir(parents=True, exist_ok=True)
    (root / "private" / "provenance" / f"{task_id}.json").write_text(json.dumps(provenance))


def _collection(root, tasks):
    """tasks: (task_id, split, lineage, seed, recording, goal)."""
    for task in tasks:
        _write(root, *task)
    (root / "trusted" / "splits").mkdir(parents=True)
    for split in ("train", "development"):
        ids = [t[0] for t in tasks if t[1] == split]
        (root / "trusted" / "splits" / f"{split}.json").write_text(json.dumps(ids))
    return build_report(root)


def _recording(seed):
    return build_alpha_recording({"C1": 5.0, "C2": 10.0}, windows_per_condition=20, noise_uv=2.0, seed=seed)


def test_clean_collection_has_no_findings_except_shared_phrasing(tmp_path):
    report = _collection(
        tmp_path,
        [
            ("t0", "train", "lin-a", 111, _recording(1), GOAL),
            ("t1", "development", "lin-b", 222, _recording(2), OTHER_GOAL),
            ("t2", "train", "lin-c", 333, _recording(3), OTHER_GOAL),
        ],
    )
    assert report["private_tokens_in_public"] == []
    assert report["split_crossings"] == {}
    assert report["reused_noise_pairs"] == []
    assert report["held_out_goal_templates"] == {"development": []}


def test_planted_leaks_are_all_found(tmp_path):
    base = _recording(1)
    scaled_copy = replace(base, data=base.data * 2.0)  # same noise, different bytes and digest
    report = _collection(
        tmp_path,
        [
            ("t0", "train", "lin-a", 111, base, GOAL),
            ("t1", "development", "lin-a", 222, _recording(2), GOAL),
            ("t2", "development", "lin-b", 333, scaled_copy, f"{OTHER_GOAL} Seed 333, alpha 7.12346."),
        ],
    )
    assert set(report["private_tokens_in_public"]) == {("t2", "seed"), ("t2", "parameter:alpha_uv")}
    assert report["split_crossings"] == {"lineage:lin-a": ["development", "train"]}
    assert [{a, b} for a, b, _ in report["reused_noise_pairs"]] == [{"t0", "t2"}]
    assert report["held_out_goal_templates"] == {
        "development": ["Using <slot> sensors, compare <slot> relative to <slot> alpha power"]
    }


@pytest.mark.parametrize(
    ("goal", "template"),
    [
        (
            GOAL + " Require 40 clean seconds per condition.",
            "Measure <slot> alpha power and report the contrast for <slot> relative to <slot>",
        ),
        (OTHER_GOAL, "Using <slot> sensors, compare <slot> relative to <slot> alpha power"),
    ],
)
def test_goal_template_masks_slots_and_drops_clauses(goal, template):
    assert resolve_goal_template(goal) == template


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
