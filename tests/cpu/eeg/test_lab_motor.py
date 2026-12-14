"""Check imagery extraction, zero-count behavior and matched electrode requests without human recordings."""

from itertools import product

import numpy as np
import pytest

from projects.eeg.lab.motor import CUES, measurements, read_run, recordings, requests
from projects.eeg.lab.task import solve


@pytest.mark.parametrize("rate", [128, 160])
def test_power_counts_and_trial_boundaries(rate):
    t = np.arange(12 * rate) / rate
    wave = 4 * np.sin(2 * np.pi * 10 * t) + 2 * np.sin(2 * np.pi * 19 * t)
    signal = np.array([wave, 40 * wave, np.zeros_like(t)])
    cues = [(rate * 3, 2.5, "left"), (rate * 6, 2.49, "left"), (rate * 10, 4.0, "right")]
    rows = list(measurements([(signal, rate, cues), (signal * 2, rate, cues)]))
    assert len(rows) == 12
    for row in rows:
        if (row["site"], row["condition"]) == ("C3", "left"):
            assert row["n"] == 2
            # Mean of powers 8 and 32 µV² for mu, 2 and 8 µV² for beta.
            assert row["value"] == (13.0 if row["feature"] == "8-13Hz" else 7.0)
        else:
            assert row["n"] == 0 and row["value"] is None
    both, single = requests(0, rows)
    for case, expected in ((both, 4), (single, 2)):
        answer = solve(case["rows"], case)
        assert answer["decision"] == "insufficient"
        assert len(answer["failed"]) == expected
        assert answer["difference"] is None
    with pytest.raises(ValueError, match="Missing imagery"):
        list(measurements([(signal, rate, cues[:1])]))


def test_assignment_is_crossed_before_measuring():
    combinations = set()
    for slot in range(24):
        both, single = requests(slot, range(12))
        assert both["pair"] == single["pair"] and both["id"] != single["id"]
        assert both["rows"] == single["rows"]
        assert both["sites"] == ["C3", "C4"] and len(single["sites"]) == 1
        assert both["question"].replace("C3 and C4 equally", single["sites"][0] + " only") == single["question"]
        assert {both["first"], both["second"]} == set(CUES)
        combinations.add((both["first"], single["sites"][0], both["minimum"], both["margin"]))
    assert combinations == set(product(CUES, ("C3", "C4"), (10, 18, 22), (0.2, 1.0)))


def test_reject_unverified_bytes(tmp_path):
    (tmp_path / "hashes").write_text("unknown manifest")
    with pytest.raises(ValueError, match="checksum"):
        list(recordings(tmp_path, download=False))
    recording = tmp_path / "bad.edf"
    recording.write_bytes(b"0" * 256)
    with pytest.raises(ValueError, match="EDF"):
        read_run(recording)


def test_edf_annotation_timing_and_average_reference(tmp_path):
    rate = 128
    header = bytearray(b" " * 16896)
    header[184:197] = b"16896   EDF+C"
    header[236:256] = b"2       1       65  "

    def field(offset, width, labels):
        for i, label in enumerate(labels):
            start = 256 + offset * 65 + i * width
            header[start : start + width] = str(label).ljust(width).encode()

    field(0, 16, ["C4..", "Cz..", "C3.."] + [f"E{i}" for i in range(61)] + ["EDF Annotations"])
    field(96, 8, ["uV"] * 64)
    field(216, 8, [rate] * 64 + [rate // 2])
    for i in [104, 120]:
        field(i, 8, [-32768] * 65)
        field(i + 8, 8, [32767] * 65)
    path = tmp_path / "imagery.edf"
    samples = np.arange(64 * rate, dtype="<i2").reshape(64, rate)
    with path.open("wb") as stream:
        stream.write(header)
        for i, cue in enumerate((b"T1", b"T2")):
            stream.write((samples + i * 5).tobytes())
            stream.write((f"+{i}.25".encode() + b"\x154.0\x14" + cue + b"\x14").ljust(rate, b"\x00"))
    x, sample_rate, cues = read_run(path)
    assert sample_rate == rate
    assert cues == [(32, 4.0, "left"), (160, 4.0, "right")]
    raw = np.hstack((samples, samples + 5))
    np.testing.assert_array_equal(x, raw[[2, 0, 1]])
    avg, _, _ = read_run(path, average_reference=True)
    np.testing.assert_array_equal(avg, x - raw.mean(axis=0))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
