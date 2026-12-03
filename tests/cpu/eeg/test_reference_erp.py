import pytest

from projects.eeg.evaluation.analytic import build_erp_recording
from projects.eeg.reference.erp import reference_erp
from projects.eeg.reference.inputs import Plan

AB = Plan("erp_mean_v0", "centroparietal3", ("condition_a", "condition_b"), 20)


def _replace(rec, **kw):
    return type(rec)(**{**rec.__dict__, **kw})


def test_constant_response_and_offset_invariance():
    for offset in (0.0, 40.0, -40.0):
        res = reference_erp(build_erp_recording({"S1": 5.0, "S2": 2.0}, offset_uv=offset), AB)
        assert res["status"] == "ok"
        assert res["condition_values"] == pytest.approx({"condition_a": 5.0, "condition_b": 2.0}, abs=1e-9)
        assert res["contrast_value"] == pytest.approx(3.0, abs=1e-9)
        assert res["direction"] == "first_higher"
    rev = reference_erp(
        build_erp_recording({"S1": 5.0, "S2": 2.0}),
        Plan("erp_mean_v0", "centroparietal3", ("condition_b", "condition_a"), 20),
    )
    assert rev["contrast_value"] == pytest.approx(-3.0, abs=1e-9)


def test_stimulus_sample_not_in_baseline_and_500ms_not_in_measurement():
    rec = build_erp_recording({"S1": 5.0, "S2": 2.0})
    data = rec.data.copy()
    for _, s, _ in rec.events:
        data[:, s] += 20e-6  # stimulus sample: would shift baseline by 0.4 µV if included
        data[:, s + 125] += 20e-6  # 500 ms sample: would add 0.4 µV to the measurement if included
        data[:, s - 51] += 20e-6  # outside the epoch entirely
    res = reference_erp(_replace(rec, data=data), AB)
    assert res["condition_values"] == pytest.approx({"condition_a": 5.0, "condition_b": 2.0}, abs=1e-9)


def test_first_and_last_measurement_samples_are_included():
    rec = build_erp_recording({"S1": 0.0, "S2": 0.0})
    data = rec.data.copy()
    for _, s, code in rec.events:
        if code == "S1":
            data[:, s + 75] += 50e-6
            data[:, s + 124] += 50e-6
    res = reference_erp(_replace(rec, data=data), AB)
    assert res["condition_values"]["condition_a"] == pytest.approx(100.0 / 50.0, abs=1e-9)


def test_last_baseline_sample_is_included():
    rec = build_erp_recording({"S1": 0.0, "S2": 0.0})
    data = rec.data.copy()
    for _, s, code in rec.events:
        if code == "S1":
            data[:, s - 1] += 50e-6
    res = reference_erp(_replace(rec, data=data), AB)
    assert res["condition_values"]["condition_a"] == pytest.approx(-1.0, abs=1e-9)


def test_incomplete_epochs_count_as_candidates():
    rec = build_erp_recording({"S1": 5.0, "S2": 2.0}, trials_per_condition=30)
    n = rec.data.shape[1]
    events = rec.events + (("early", 10, "S1"), ("late", n - 150, "S1"))
    res = reference_erp(_replace(rec, events=events), AB)
    a = res["conditions"]["condition_a"]
    assert a["n_candidates"] == 32 and a["n_accepted"] == 30
    assert set(a["rejected"].values()) == {"incomplete"}


def test_trial_rejection_retention_and_unmapped_codes():
    rec = build_erp_recording({"S1": 5.0, "S2": 2.0}, trials_per_condition=30)
    data = rec.data.copy()
    s1 = [s for _, s, c in rec.events if c == "S1"]
    for s in s1[:10]:
        data[1, s + 10] = 200e-6  # ptp > 150 µV on CPz
    events = rec.events + (("other", rec.events[-1][1] + 300, "S9"),)
    res = reference_erp(_replace(rec, data=data, events=events), AB)
    a = res["conditions"]["condition_a"]
    assert a["n_accepted"] == 20 and set(a["rejected"].values()) == {"high_amplitude"}
    assert res["condition_values"]["condition_a"] == pytest.approx(5.0, abs=1e-9)
    for s in s1[10:11]:
        data[1, s + 10] = 200e-6
    assert reference_erp(_replace(rec, data=data), AB)["reason"] == "insufficient_clean_trials"


def test_qc_happens_before_baseline_correction():
    # A +149 µV step that the baseline would remove still counts toward ptp before correction.
    rec = build_erp_recording({"S1": 5.0, "S2": 2.0})
    data = rec.data.copy()
    eid, s, _ = rec.events[0]
    data[1, s - 50 : s] -= 146e-6
    res = reference_erp(_replace(rec, data=data), AB)
    assert res["conditions"]["condition_a"]["rejected"] == {eid: "high_amplitude"}


def test_parietal1_minimum_and_missing_channels():
    rec = build_erp_recording({"S1": 5.0, "S2": 2.0}, channels=("Fz", "CPz", "Pz2", "POz"))
    res = reference_erp(rec, AB)
    assert res["status"] == "ok" and res["excluded_channels"] == {"Pz": "missing"}
    p1 = Plan("erp_mean_v0", "parietal1", ("condition_a", "condition_b"), 20)
    assert reference_erp(rec, p1)["reason"] == "insufficient_roi_channels"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
