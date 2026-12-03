"""Optional third check against MNE with every parameter explicit; skipped where MNE is absent (the Halo image)."""

import numpy as np
import pytest

from projects.eeg.evaluation.analytic import ERP_CHANNELS
from projects.eeg.reference.erp import reference_erp
from projects.eeg.reference.inputs import Plan, Recording
from projects.eeg.reference.spectral import alpha_band_power_uv2

mne = pytest.importorskip("mne")


def test_alpha_power_matches_mne_psd_array_welch():
    rng = np.random.default_rng(11)
    seg = rng.normal(0.0, 8e-6, (3, 500)) + rng.normal(0.0, 1e-6, (3, 1))
    psd, freqs = mne.time_frequency.psd_array_welch(
        seg,
        sfreq=250.0,
        fmin=0.0,
        fmax=125.0,
        n_fft=500,
        n_per_seg=500,
        n_overlap=0,
        window="hamming",
        average="mean",
        remove_dc=True,
        verbose="error",
    )
    band = (freqs >= 8.0) & (freqs < 13.0)
    np.testing.assert_allclose(alpha_band_power_uv2(seg), psd[:, band].sum(axis=1) * 0.5 * 1e12, rtol=1e-10)


def test_erp_mean_matches_mne_epochs_with_exclusive_endpoints():
    rng = np.random.default_rng(12)
    n = 40 * 300 + 400
    data = rng.normal(0.0, 5e-6, (len(ERP_CHANNELS), n))
    events = tuple((f"ev{k}", 100 + 300 * k, "S1" if k % 2 == 0 else "S2") for k in range(40))
    rec = Recording(
        data=data,
        sfreq=250.0,
        ch_names=ERP_CHANNELS,
        unit="V",
        reference="average",
        ch_types=("eeg",) * len(ERP_CHANNELS),
        events=events,
        condition_map={"S1": "condition_a", "S2": "condition_b"},
    )
    ours = reference_erp(rec, Plan("erp_mean_v0", "centroparietal3", ("condition_a", "condition_b"), 20))
    assert ours["status"] == "ok" and ours["conditions"]["condition_a"]["n_accepted"] == 20

    raw = mne.io.RawArray(data, mne.create_info(list(ERP_CHANNELS), 250.0, "eeg"), verbose="error")
    ev = np.array([[s, 0, 1 if c == "S1" else 2] for _, s, c in events])
    # MNE includes both baseline endpoints: (-0.2, 0.0) would include the stimulus sample, so stop one sample earlier.
    epochs = mne.Epochs(
        raw,
        ev,
        {"a": 1, "b": 2},
        tmin=-0.2,
        tmax=0.796,
        baseline=(-0.2, -0.004),
        picks=["CPz", "Pz", "POz"],
        reject=None,
        flat=None,
        preload=True,
        verbose="error",
    )
    t = epochs.times
    meas = (t >= 0.3 - 1e-9) & (t < 0.5 - 1e-9)
    assert meas.sum() == 50 and len(t) == 250
    for label, key in (("condition_a", "a"), ("condition_b", "b")):
        mne_mean = epochs[key].get_data()[:, :, meas].mean() * 1e6
        assert ours["condition_values"][label] == pytest.approx(mne_mean, abs=1e-9)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
