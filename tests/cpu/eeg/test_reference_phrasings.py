"""Held-out phrasings determine the plan as fully as the training templates and share none of their wording."""

import itertools
import re

import pytest

from projects.eeg.contracts.records import AnalysisPlan
from projects.eeg.evaluation.phrasings import FAMILIES, FLAG_TEXT, LABELS, MINIMUM_TEXT, build_goal

ROI_CHANNELS = {"posterior4": {"O1", "O2", "P3", "P4"}, "occipital2": {"O1", "O2"}}
ROI_COUNT = {"posterior4": "four", "occipital2": "two"}


def _plans():
    for roi, contrast, minimum, apply in itertools.product(
        ROI_CHANNELS, (["eyes_closed", "eyes_open"], ["eyes_open", "eyes_closed"]), (10, 20), (True, False)
    ):
        yield AnalysisPlan(
            protocol_id="alpha_welch_v0",
            roi_profile=roi,
            contrast=contrast,
            condition_map={"C1": "eyes_closed", "C2": "eyes_open"},
            minimum_count=minimum,
            apply_supplied_flags=apply,
        )


@pytest.mark.parametrize("family", FAMILIES)
def test_goal_states_every_plan_field(family):
    for plan, has_flags in itertools.product(_plans(), (True, False)):
        goal = build_goal(family, plan, has_flags)
        first, second = (LABELS[label] for label in plan.contrast)
        assert goal.index(first) < goal.index(second)
        channels = set(re.findall(r"\b[OP][1-4]\b", goal))
        assert channels == ROI_CHANNELS[plan.roi_profile] or (
            not channels and ROI_COUNT[plan.roi_profile] in goal.split()
        )
        assert (MINIMUM_TEXT[20] in goal) == (plan.minimum_count == 20)
        assert (FLAG_TEXT[True] in goal) == (has_flags and plan.apply_supplied_flags)
        assert (FLAG_TEXT[False] in goal) == (has_flags and not plan.apply_supplied_flags)
        assert "relative to" not in goal


@pytest.mark.parametrize("family", FAMILIES)
def test_distinct_plans_never_share_a_goal(family):
    # With flags present every plan field changes the goal; without them apply_supplied_flags is moot.
    goals = {}
    for plan in _plans():
        goal = build_goal(family, plan, has_flags=True)
        assert goals.setdefault(goal, plan) == plan
    assert len(goals) == 16


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
