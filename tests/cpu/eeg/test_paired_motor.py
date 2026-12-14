"""Validate paired imagery extraction with synthetic runs only."""

import numpy as np
import pytest

from projects.eeg.lab import paired_motor


@pytest.mark.parametrize("rate", [128, 160])
def test_linear_power_and_cue_windows(rate, monkeypatch):
    # Isolate window placement from filter transients at synthetic amplitude steps.
    monkeypatch.setattr(paired_motor, "sosfiltfilt", lambda sos, signal, axis: signal)
    t = np.arange(2 * rate) / rate
    wave = np.sin(2 * np.pi * 10 * t)
    signal = np.zeros((3, 9 * rate // 2))
    signal[:, : 2 * rate] = np.array([4, 80, 0.1])[:, None] * wave
    signal[:, -2 * rate :] = np.array([8, 2, 5])[:, None] * wave
    signal[:, 2 * rate : 5 * rate // 2] = 1000
    cues = [(2 * rate - 1, 3, "right"), (2 * rate, 2.49, "left"), (2 * rate, 2.5, "left"), (2 * rate + 1, 3, "right")]
    epochs = list(paired_motor._epochs(signal, rate, cues, 0))
    assert [row[:3] for row in epochs] == [("left", "C3", 3), ("left", "C4", 3)]
    np.testing.assert_allclose([row[3:] for row in epochs], [[8, 32, 16], [3200, 2, 160]], rtol=1e-6)


def test_local_runs_keep_low_counts_and_number_trials_across_runs(tmp_path, monkeypatch):
    def recordings(root, download):
        assert root == tmp_path and download is False
        yield [root / "S086R04.edf", root / "S086R08.edf"]

    rate = 160
    t = np.arange(12 * rate) / rate
    wave = 4 * np.sin(2 * np.pi * 10 * t) + 2 * np.sin(2 * np.pi * 20 * t)
    signal = np.stack((wave, wave, np.zeros_like(t)))
    monkeypatch.setattr(paired_motor.motor, "recordings", recordings)
    monkeypatch.setattr(paired_motor.motor, "read_run", lambda path: (signal, rate, [(5 * rate, 4, "right")]))
    table = paired_motor.rows(tmp_path)
    assert [row[:4] for row in table] == [("S086", "right", s, i) for i in (1, 2) for s in ("C3", "C4")]
    np.testing.assert_allclose([row[4:6] for row in table], 8, rtol=1e-3)
    signal.fill(0)
    with pytest.raises(ValueError, match="S086"):
        paired_motor.rows(tmp_path)


def test_power_requires_positive_baseline_and_finite_values(monkeypatch):
    rate = 160
    signal = np.tile(np.sin(2 * np.pi * 10 * np.arange(8 * rate) / rate), (3, 1))
    cues = [(3 * rate, 4, "left")]
    psd = np.ones((2, 3, 1))
    psd[0, 0] = 0
    psd[1, 1] = 0
    monkeypatch.setattr(paired_motor, "periodogram", lambda windows, fs, window: (np.array([10]), psd))
    epochs = list(paired_motor._epochs(signal, rate, cues, 0))
    assert [(row[1], row[4]) for row in epochs] == [("C4", 0), ("Cz", 0.5)]
    psd[0, 1] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        list(paired_motor._epochs(signal, rate, cues, 0))


def test_reject_unknown_recordings(tmp_path):
    (tmp_path / "hashes").write_text("unverified")
    with pytest.raises(ValueError, match="checksum"):
        paired_motor.rows(tmp_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
