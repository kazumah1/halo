"""LEMON acquisition, pairing and spectral controls without human recordings."""

from collections import Counter

import numpy as np
import pytest

from projects.eeg.evaluation.trajectory_audit import stated_minimum
from projects.eeg.transfer_study.lemon import request
from projects.eeg.transfer_study.lemon_power import contrast, convert, site_summary
from projects.eeg.transfer_study.lemon_source import RATE, SUBJECTS, starts


@pytest.mark.parametrize("first", ["S200", "S210"])
def test_markers_are_one_based_and_follow_the_actual_order(first):
    second = "S210" if first == "S200" else "S200"
    codes = [first] * 30 + [second] * 30 + [first]
    events = [f"Mk{i + 1}=Stimulus,{code},{5 + i * 5000},1,0" for i, code in enumerate(codes)]
    assert starts("\n".join(events)) == ((4, 150004) if first == "S200" else (150004, 4))
    for index in (0, 14, 30, 60):
        with pytest.raises(ValueError):
            starts("\n".join(events[:index] + events[index + 1 :]))
    with pytest.raises(ValueError):
        starts("\n".join(events).replace(",150005,", ",150003,"))


def test_direction_is_the_only_change_within_each_recording():
    goals = set()
    cells = Counter()
    assert len(set(SUBJECTS)) == 24
    for i in range(len(SUBJECTS)):
        left, plan = request(i, False)
        right, other = request(i, True)
        assert plan.contrast == ["eyes_closed", "eyes_open"]
        assert other.contrast == plan.contrast[::-1]
        assert plan.model_dump(exclude={"contrast"}) == other.model_dump(exclude={"contrast"})
        assert (
            left.replace("eyes closed", "tmp").replace("eyes open", "eyes closed").replace("tmp", "eyes open") == right
        )
        assert stated_minimum(left)[2] == plan.minimum_count
        cells[plan.roi_profile, plan.minimum_count, stated_minimum(left)[0]] += 1
        goals.update((left, right))
    assert len(goals) == 48
    assert len(cells) == 8 and set(cells.values()) == {3}


def test_mean_power_and_independent_site_rejection():
    t = np.arange(15000) / 250
    opened = 1e-6 * (4 * np.sin(2 * np.pi * 9 * t) + 2 * np.sin(2 * np.pi * 19 * t))
    data = np.array([[opened] * 4, [2 * opened] * 4])
    data[1, 3, :5500] = 0
    partial = contrast(data, 250, 4, 20)
    assert partial == {"clean_windows": [30, 19], "db": None}
    assert contrast(data, 250, 4, 10)["db"] == pytest.approx(10 * np.log10(4))
    assert contrast(data, 250, 2, 20)["clean_windows"] == [30, 30]
    sites = site_summary(data)
    assert sites["P4"]["eyes_closed"]["clean_windows"] == 19
    assert sites["P3"]["eyes_closed"]["clean_windows"] == 30
    row = sites["O1"]["eyes_open"]
    assert row["alpha_db"] == pytest.approx(10 * np.log10(8))
    assert row["beta_db"] == pytest.approx(10 * np.log10(2))
    assert row["low_alpha_db"] == pytest.approx(row["alpha_db"])
    assert row["high_alpha_db"] is None


def test_native_and_decimated_sinusoid_contrast_agree():
    wave = 2e-6 * np.sin(2 * np.pi * 10 * np.arange(60 * RATE) / RATE)
    native, converted = convert(np.array([[wave] * 4, [wave * 3] * 4]))
    for series, rate in ((native, RATE), (converted, 250)):
        assert contrast(series, rate, 4, 20)["db"] == pytest.approx(10 * np.log10(9))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
