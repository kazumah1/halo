import math

import numpy as np
import pytest
import scipy.signal

from projects.eeg.evaluation.analytic import build_alpha_recording, sinusoid
from projects.eeg.reference.inputs import DatasetValidationError, Plan
from projects.eeg.reference.qc import direction
from projects.eeg.reference.spectral import ALPHA_BINS, alpha_band_power_uv2, reference_alpha

EC_EO = Plan("alpha_welch_v0", "posterior4", ("eyes_closed", "eyes_open"), 10)
DB_X2 = 20.0 * math.log10(2.0)  # amplitude doubling = power x4 = 6.020599913 dB


def _replace(rec, **kw):
    return type(rec)(**{**rec.__dict__, **kw})


def test_coherent_10hz_10uv_integrates_to_50uv2():
    seg = np.tile(sinusoid(500, 10.0, 10.0), (3, 1))
    np.testing.assert_allclose(alpha_band_power_uv2(seg), 50.0, rtol=0, atol=1e-10)


def test_doubled_amplitude_gives_6p0206_db_and_order_sets_sign():
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0})
    res = reference_alpha(rec, EC_EO)
    assert res["status"] == "ok"
    assert res["condition_values"]["eyes_closed"] == pytest.approx(50.0, abs=1e-9)
    assert res["condition_values"]["eyes_open"] == pytest.approx(12.5, abs=1e-9)
    assert res["contrast_value"] == pytest.approx(DB_X2, abs=1e-9)
    assert res["direction"] == "first_higher"
    rev = reference_alpha(rec, Plan("alpha_welch_v0", "posterior4", ("eyes_open", "eyes_closed"), 10))
    assert rev["contrast_value"] == pytest.approx(-DB_X2, abs=1e-9)
    assert rev["direction"] == "second_higher"


def test_bins_are_8_inclusive_to_13_exclusive():
    assert [k * 0.5 for k in ALPHA_BINS] == [8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5]


@pytest.mark.parametrize(
    ("freq", "expected"),
    [
        # periodic Hamming DFT = 0.54 at the bin and -0.23 at each neighbour, so a coherent tone puts
        # 0.0529/0.3974 of 50 µV² in each neighbour bin.
        (13.0, 50.0 * 0.0529 / 0.3974),
        (8.0, 50.0 * (0.2916 + 0.0529) / 0.3974),
        (12.5, 50.0 * (0.2916 + 0.0529) / 0.3974),
        (7.0, 0.0),
        (14.0, 0.0),
    ],
)
def test_band_edge_leakage_is_exact(freq, expected):
    got = alpha_band_power_uv2(sinusoid(500, freq, 10.0)[None, :])[0]
    assert got == pytest.approx(expected, abs=1e-9)


def test_matches_scipy_welch_on_noise():
    rng = np.random.default_rng(7)
    seg = rng.normal(0.0, 10e-6, (4, 500)) + 3e-6
    f, pxx = scipy.signal.welch(
        seg, fs=250.0, window="hamming", nperseg=500, noverlap=0, detrend="constant", scaling="density", axis=-1
    )
    band = (f >= 8.0) & (f < 13.0)
    expected = pxx[:, band].sum(axis=1) * 0.5 * 1e12
    np.testing.assert_allclose(alpha_band_power_uv2(seg), expected, rtol=1e-11)


def test_flat_and_missing_channels_are_excluded_with_reasons():
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0}, channels=("Fz", "O1", "O2", "P3", "P4"))
    data = rec.data.copy()
    data[4] = 1e-3  # P4 constant: ptp 0 < 0.5 µV
    res = reference_alpha(_replace(rec, data=data), EC_EO)
    assert res["status"] == "ok"
    assert res["eligible_channels"] == ["O1", "O2", "P3"]
    assert res["excluded_channels"] == {"P4": "global_flat"}

    data[3] = np.nan  # P3 all nonfinite
    res = reference_alpha(_replace(rec, data=data), EC_EO)
    assert res["status"] == "abstain" and res["reason"] == "insufficient_roi_channels"
    assert res["abstain_detail"]["excluded"] == {"P3": "insufficient_observations", "P4": "global_flat"}

    occ = Plan("alpha_welch_v0", "occipital2", ("eyes_closed", "eyes_open"), 10)
    no_o2 = _replace(rec, ch_names=("Fz", "O1", "X2", "P3", "P4"))
    res = reference_alpha(no_o2, occ)
    assert res["reason"] == "insufficient_roi_channels"
    assert res["abstain_detail"]["excluded"] == {"O2": "missing"}


def test_supplied_bad_channel_applies_only_when_requested():
    rec = _replace(build_alpha_recording({"C1": 5.0, "C2": 10.0}), bad_channels=("O1",))
    assert reference_alpha(rec, EC_EO)["excluded_channels"] == {"O1": "supplied_bad"}
    keep = Plan("alpha_welch_v0", "posterior4", ("eyes_closed", "eyes_open"), 10, apply_supplied_flags=False)
    assert reference_alpha(rec, keep)["excluded_channels"] == {}


def test_flatness_threshold_equality_passes():
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0})
    data = rec.data.copy()
    data[1] = 0.0
    data[1, 7] = 0.5e-6  # ptp exactly 0.5 µV -> not flat
    out = reference_alpha(_replace(rec, data=data), EC_EO)
    assert "O1" not in out["excluded_channels"]
    data[1, 7] = 0.4e-6
    assert reference_alpha(_replace(rec, data=data), EC_EO)["excluded_channels"] == {"O1": "global_flat"}


def test_window_ptp_threshold_equality_and_nonfinite():
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0})
    data = rec.data.copy()
    w = slice(10000, 10500)  # first eyes_closed window
    data[1, w] = 0.0
    data[1, 10000] = 150e-6  # ptp exactly 150 µV -> accepted
    res = reference_alpha(_replace(rec, data=data), EC_EO)
    assert "10000:10500" in res["conditions"]["eyes_closed"]["accepted"]
    data[1, 10000] = 150.001e-6
    res = reference_alpha(_replace(rec, data=data), EC_EO)
    assert res["conditions"]["eyes_closed"]["rejected"] == {"10000:10500": "high_amplitude"}
    data[1, 10000] = np.nan
    res = reference_alpha(_replace(rec, data=data), EC_EO)
    assert res["conditions"]["eyes_closed"]["rejected"] == {"10000:10500": "nonfinite"}
    # A rejection on an excluded channel does not reject the window.
    data[0, w] = 1.0  # Fz is not in the ROI
    data[1, 10000] = 0.0
    data[1, w] = sinusoid(500, 10.0, 5.0)
    assert reference_alpha(_replace(rec, data=data), EC_EO)["conditions"]["eyes_closed"]["rejected"] == {}


def test_bad_span_overlap_is_half_open():
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0})
    # [9990, 10000) touches eyes_closed's first window and overlaps eyes_open's last one.
    touching = reference_alpha(_replace(rec, bad_spans=((9990, 10000),)), EC_EO)["conditions"]
    assert touching["eyes_closed"]["rejected"] == {}
    assert touching["eyes_open"]["rejected"] == {"9500:10000": "supplied_bad_span"}
    one_sample = _replace(rec, bad_spans=((10499, 10500),))
    assert reference_alpha(one_sample, EC_EO)["conditions"]["eyes_closed"]["rejected"] == {
        "10000:10500": "supplied_bad_span"
    }


@pytest.mark.parametrize(("n_bad", "status"), [(10, "ok"), (11, "abstain")])
def test_retention_and_minimum_boundaries(n_bad, status):
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0}, windows_per_condition=20)
    data = rec.data.copy()
    for k in range(n_bad):  # reject the first n_bad eyes_closed windows
        data[1, 10000 + 500 * k] = np.nan
    res = reference_alpha(_replace(rec, data=data), EC_EO)
    assert res["status"] == status
    if status == "abstain":
        assert res["reason"] == "insufficient_clean_windows"
        assert res["abstain_detail"]["failed_conditions"] == ["eyes_closed"]


def test_minimum_count_requires_exact_number():
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0}, windows_per_condition=20)
    plan20 = Plan("alpha_welch_v0", "posterior4", ("eyes_closed", "eyes_open"), 20)
    assert reference_alpha(rec, plan20)["status"] == "ok"
    data = rec.data.copy()
    data[1, 10000] = np.nan
    res = reference_alpha(_replace(rec, data=data), plan20)
    assert res["reason"] == "insufficient_clean_windows"


def test_tails_are_discarded_and_spans_never_joined():
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0})
    spans = ((0, 10000, "C2"), (10000, 15250, "C1"), (15250, 20000, "C1"))
    res = reference_alpha(_replace(rec, spans=spans), EC_EO)
    eo = res["conditions"]["eyes_open"]
    assert eo["n_candidates"] == 10 + 9
    assert eo["discarded_tail_samples"] == 250 + 250
    assert "15250:15750" in eo["candidates"]


@pytest.mark.parametrize(
    "cmap", [None, {}, {"C1": "eyes_open"}, {"C1": "eyes_open", "C2": "eyes_closed", "C3": "eyes_closed"}]
)
def test_missing_or_ambiguous_mapping_abstains(cmap):
    rec = _replace(build_alpha_recording({"C1": 5.0, "C2": 10.0}), condition_map=cmap)
    res = reference_alpha(rec, EC_EO)
    assert (res["status"], res["reason"]) == ("abstain", "insufficient_metadata")
    assert res["contrast_value"] is None and res["condition_values"] is None


def test_mapped_condition_with_no_observations_is_insufficient_data():
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0})
    res = reference_alpha(_replace(rec, spans=tuple(s for s in rec.spans if s[2] != "C1")), EC_EO)
    assert res["reason"] == "insufficient_clean_windows"


@pytest.mark.parametrize("field", ["ch_names", "ch_types", "unit", "reference"])
def test_missing_core_metadata_abstains(field):
    res = reference_alpha(_replace(build_alpha_recording({"C1": 5.0, "C2": 10.0}), **{field: None}), EC_EO)
    assert res["reason"] == "insufficient_metadata"


@pytest.mark.parametrize("change", [{"sfreq": 256.0}, {"unit": "uV"}])
def test_out_of_contract_input_is_a_validation_error_not_abstention(change):
    with pytest.raises(DatasetValidationError):
        reference_alpha(_replace(build_alpha_recording({"C1": 5.0, "C2": 10.0}), **change), EC_EO)


def test_power_floor_abstains():
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0}, freq_hz=2.0)  # no in-band power at all
    res = reference_alpha(rec, EC_EO)
    assert res["reason"] == "unresolvable_band_power"
    assert res["abstain_detail"]["failed_conditions"] == ["eyes_closed", "eyes_open"]


def test_within_resolution_direction():
    res = reference_alpha(build_alpha_recording({"C1": 10.0, "C2": 10.0}, noise_uv=0.0), EC_EO)
    assert res["contrast_value"] == pytest.approx(0.0, abs=1e-9)
    assert res["direction"] == "within_resolution"


def test_powers_are_arithmetic_means_before_the_log_ratio():
    # eyes_closed: half its windows at 10 µV (50 µV²), half at 20 µV (200 µV²) -> 125, not 100.
    # eyes_open: O1/O2 at 10 µV, P3/P4 at 5 µV -> (50+50+12.5+12.5)/4 = 31.25 µV².
    rec = build_alpha_recording({"C1": 10.0, "C2": 10.0})
    data = rec.data.copy()
    data[:, 15000:20000] *= 2.0
    data[3:5, 0:10000] *= 0.5
    res = reference_alpha(_replace(rec, data=data), EC_EO)
    assert res["condition_values"]["eyes_closed"] == pytest.approx(125.0, abs=1e-9)
    assert res["condition_values"]["eyes_open"] == pytest.approx(31.25, abs=1e-9)
    assert res["contrast_value"] == pytest.approx(10.0 * math.log10(125.0 / 31.25), abs=1e-9)


@pytest.mark.parametrize(
    ("db", "expected"),
    [
        (0.05, "within_resolution"),
        (-0.05, "within_resolution"),
        (0.15, "first_higher"),
        (-0.15, "second_higher"),
    ],
)
def test_direction_uses_a_0p1_db_resolution_band(db, expected):
    ratio = 10.0 ** (db / 20.0)
    res = reference_alpha(build_alpha_recording({"C1": 10.0, "C2": 10.0 * ratio}), EC_EO)
    assert res["contrast_value"] == pytest.approx(db, abs=1e-9)
    assert res["direction"] == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.1, "within_resolution"),
        (-0.1, "within_resolution"),
        (np.nextafter(0.1, 1.0), "first_higher"),
        (np.nextafter(-0.1, -1.0), "second_higher"),
    ],
)
def test_direction_threshold_equality_is_within_resolution(value, expected):
    assert direction(value) == expected


def test_empty_reference_and_unmapped_span_code_are_missing_metadata():
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0})
    assert reference_alpha(_replace(rec, reference=""), EC_EO)["reason"] == "insufficient_metadata"
    extra = _replace(rec, spans=((0, 9000, "C1"), (9000, 10000, "C9"), (10000, 20000, "C2")))
    res = reference_alpha(extra, EC_EO)
    assert res["reason"] == "insufficient_metadata"
    assert res["abstain_detail"] == {"unmapped_span_codes": ["C9"]}


def test_signal_reasons_take_precedence_over_bad_span():
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0})
    data = rec.data.copy()
    data[1, 10000] = np.nan
    res = reference_alpha(_replace(rec, data=data, bad_spans=((10000, 10001),)), EC_EO)
    assert res["conditions"]["eyes_closed"]["rejected"] == {"10000:10500": "nonfinite"}


def test_committed_mapping_must_equal_recording_mapping():
    rec = build_alpha_recording({"C1": 5.0, "C2": 10.0})
    swapped = Plan(
        "alpha_welch_v0",
        "posterior4",
        ("eyes_closed", "eyes_open"),
        10,
        condition_map={"C1": "eyes_closed", "C2": "eyes_open"},
    )
    with pytest.raises(DatasetValidationError):
        reference_alpha(rec, swapped)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
