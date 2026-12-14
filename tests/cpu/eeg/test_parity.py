"""Composition holdouts preserve every lower-order factor combination in training."""

from collections import Counter
from itertools import combinations, product
from random import Random

import pytest

from projects.eeg.transfer_study import parity


def _plan(code):
    return {
        "roi_profile": "occipital2" if code & 8 else "posterior4",
        "contrast": ["eyes_open", "eyes_closed"] if code & 4 else ["eyes_closed", "eyes_open"],
        "apply_supplied_flags": bool(code & 2),
        "minimum_count": 20 if code & 1 else 10,
    }


def test_fold_decodes_verifier_and_both_request_units():
    for code in range(16):
        plan = _plan(code)
        assert parity.setting(plan) == code
        expected = sum(map(int, f"{code:04b}")) % 2
        assert parity.fold(plan) == expected
        count = plan.pop("minimum_count")
        for amount, unit in ((count * 2, "seconds"), (count, "windows")):
            assert parity.fold(plan | {"minimum": {"amount": amount, "unit": unit}}) == expected


def test_folds_match_original_shuffle_and_cover_all_triples():
    axes = (["posterior4", "occipital2"], [False, True], [False, True], [10, 20])
    schedule = list(product(*axes, ["windows", "seconds"])) * 4 + list(product(*axes, ["windows"]))
    Random(41235).shuffle(schedule)
    groups = [[], []]
    for (roi, reverse, flags, count, unit), (code, encoding) in zip(schedule, parity.settings(), strict=True):
        plan = _plan(code)
        assert (
            plan["roi_profile"],
            plan["contrast"][0] == "eyes_open",
            plan["apply_supplied_flags"],
            plan["minimum_count"],
            encoding,
        ) == (roi, reverse, flags, count, unit)
        groups[parity.fold(plan)].append(f"{code:04b}")
    assert set(groups[0]).isdisjoint(groups[1])
    for group in groups:
        assert len(group) == 72
        for cols in combinations(range(4), 3):
            counts = Counter(tuple(bits[i] for i in cols) for bits in group)
            assert counts == dict.fromkeys(product("01", repeat=3), 9)


@pytest.mark.parametrize(
    "override",
    [
        {"contrast": ["eyes_open", "eyes_open"]},
        {"minimum_count": 30},
        {"minimum_count": 10.0},
        {"minimum": {"unit": "seconds", "amount": 21}},
        {"minimum": {"unit": "minutes", "amount": 20}},
        {"apply_supplied_flags": "false"},
        {"roi_profile": "central"},
    ],
)
def test_parity_rejects_out_of_panel_plans(override):
    plan = _plan(0)
    if "minimum" in override:
        plan.pop("minimum_count")
    with pytest.raises(ValueError):
        parity.fold(plan | override)


def test_split_refuses_unreviewed_source(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="original"):
        parity.split(tmp_path, tmp_path / "split")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
