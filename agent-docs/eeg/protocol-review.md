# EEG v0 protocol review (T3)

Scientific review of the launch kit's `SPEC.md` protocols `alpha_welch_v0` and `erp_mean_v0`, with what was verified, what the independent reference in `projects/eeg/reference/` decides where the spec is silent, and questions the contract owner (Codex) must freeze. Every threshold here is a project convention, not a competition rule and not a published EEG standard.

## Verified claims

All numbers below were reproduced by `tests/cpu/eeg/test_reference_alpha.py`, `test_reference_erp.py` and `test_reference_mne.py` (49 tests; host Python 3.12, NumPy 2.4.6, SciPy 1.17.1, MNE 1.13.2; not yet run in the Halo image).

| Claim | Result |
| --- | --- |
| 10 Hz, 10 µV-peak coherent sinusoid integrates to 50 µV² over bins 16–25 | Exact to 1e-10. The periodic Hamming DFT is nonzero only at the tone bin and its two neighbours (0.54, −0.23, −0.23), so no energy leaves bins 19–21. |
| Doubling amplitude gives 6.020599913 dB | Exact. |
| Bins 16–25 are 8.0 ≤ f < 13.0 Hz | Exact. |
| A 13 Hz tone puts power below 13 Hz | Yes: 50 × 0.0529 / 0.3974 = 6.6558 µV² in bin 25. An 8 Hz tone keeps only 43.344 µV² in band (bin 15 is excluded). Both are pinned by tests. |
| `scipy.signal.welch(window="hamming", nperseg=500, noverlap=0, detrend="constant", scaling="density")` equals the spec | Yes, to 1e-11 relative. `get_window("hamming", 500)` is periodic. |
| MNE `psd_array_welch` with explicit options equals the spec | Yes, to 1e-10 relative. |
| MNE `Epochs(tmin=-0.2, tmax=0.796, baseline=(-0.2, -0.004))` equals the ERP contract | Yes, to 1e-9 µV. `baseline=(-0.2, 0)` includes the stimulus sample and does not. |
| Demeaning each window matters for alpha | It does not: a constant only reaches bins 0–1 under a periodic Hamming taper. Harmless, but a mutation removing it is undetectable by design. |

## Traps that look right and are not

Measured by `projects/eeg/evaluation/pipelines.py` on 200 random 1/f-plus-alpha windows (alpha) and 200 random 20-trial, 3-channel conditions (ERP), seed 0. "Undetected" is the share of cases where the wrong pipeline lands within the proposed grader tolerance (power 1e-4 µV² + 1e-4 relative; ERP 0.001 µV).

| Wrong pipeline | Undetected |
| --- | --- |
| `np.hamming` (symmetric) instead of periodic | 9.3% |
| Linear instead of constant detrend | 45.5% |
| 1000-point zero-padded FFT | 4.1% |
| Inclusive 13 Hz bin | 1.0% |
| Trapezoid integration | 0.1% |
| Hann, boxcar, 250-sample 50% overlap, `scaling="spectrum"`, sum without ×0.5 Hz | 0% |
| ERP baseline includes the stimulus sample | 7% |
| ERP measurement includes the 500 ms sample | 3% |
| ERP measurement shifted one sample late | 4% |
| ERP 100 ms baseline / no baseline | 0.5% / 0% |

Consequences:

1. **Production-versus-reference agreement must be tested near machine precision** (relative 1e-9 on identical inputs), not at the grader tolerance. At grader tolerance a symmetric-window bug in the production tool passes about one window in eleven.
2. **The grader cannot rely on numbers alone to detect a deviant analysis.** It must check plan identity and the trusted execution receipt. Numbers are a final consistency check.
3. Because typed tools compute every number, these variants matter mainly for tool/grader bugs and for fabricated submissions, not for policy choices. If a later version exposes arbitrary code execution, the tolerance argument above becomes a policy-level loophole.

## Decisions the reference makes where SPEC is silent

Each needs Codex to confirm or override in the contract. The reference changes to match the frozen answer.

- **Q1. Threshold comparison domain.** Samples are converted to µV first (`x * 1e6`), then `max − min` over finite samples is compared with 0.5 and 150. Comparing in volts against `5e-7`/`1.5e-4` can differ by one ulp at exact equality. Boundary fixtures should use values that round-trip identically in both domains (0.5, 150.0 and 0.4 do on the tested build).
- **Q2. Window/epoch rejection reason precedence.** `nonfinite`, then `ptp_high`, then `ptp_low`, then `bad_span`; ERP adds `incomplete` before all of them. The grader requires exact reason codes, so the order must be frozen.
- **Q3. Channel-name matching.** Exact and case-sensitive (`CPz` ≠ `CPZ`). Case-insensitive matching risks `Fp1`/`FP1` collisions.
- **Q4. Channel exclusion precedence.** `missing`, then `supplied_bad`, then `insufficient_observations`, then `global_flat`; one reason per channel.
- **Q5. Ambiguous mapping.** A requested label must map from exactly one observed code; zero or several gives `insufficient_metadata`. The alternative, pooling several codes, is equally defensible but must be chosen once.
- **Q6. Supplied flags scope.** `apply_supplied_flags` gates both `bad_channels` and `bad_spans`. SPEC only says this for channels.
- **Q7. Abstention detail for count failures.** Both conditions are evaluated before abstaining and every failing condition is listed in order.
- **Q8. Power floor.** Checked per condition after retention; both failing conditions are listed.
- **Q9. Missing core metadata.** `ch_names`, `unit` or `reference` null gives `insufficient_metadata` before the mapping check. A declared unit other than `V` or a rate other than 250 Hz raises a dataset validation error, never an abstention.

## Scientific concerns to settle before training

- **Direction labels near ±0.1.** The direction rule uses the unrounded value, and the dB tolerance is 0.001. A submission inside tolerance but on the other side of ±0.1 fails. The generator should keep measured contrasts at least 0.01 dB (0.01 µV for ERP) from ±0.1 except in deliberate boundary cases, or the grader should derive direction from the reference only.
- **Stored reference.** If the recording reference is an ROI channel (for example O1-referenced data), that channel is identically zero, becomes `global_flat` and can force `insufficient_roi_channels`. This is correct under the contract and a good hard case; the generator should include it deliberately rather than by accident.
- **Window independence.** Consecutive non-overlapping windows from one span are not independent samples; the protocol reports a descriptive mean, not a test. Nothing in the submission should be read as statistical significance (SPEC trap 5).
- **Fixed thresholds.** 150 µV peak-to-peak and 0.5 µV flatness are benchmark conventions. MNE notes that suitable rejection thresholds depend on the data and hardware; the writeup must not present them as recommended practice.
- **ERP measurement is not a component.** The 300–500 ms mean is a fixed-window measurement. The goal text must not call it "the P300".
- **Headroom.** With typed tools, the remaining policy decisions are: which ROI profile and minimum the goal asks for, the observed code-to-label mapping, the contrast order, whether supplied flags apply, and when to abstain. If a template controller that parses the goal with a few regular expressions solves the suite, there is nothing to train. The pilot must measure that before data generation scales (see the evaluation design).

## Reproduce

```bash
python -m pytest -m cpu tests/cpu/eeg/test_reference_alpha.py tests/cpu/eeg/test_reference_erp.py tests/cpu/eeg/test_reference_mne.py -q
python -c "from projects.eeg.evaluation.pipelines import alpha_discriminability, erp_discriminability; print(alpha_discriminability()); print(erp_discriminability())"
```

`test_reference_mne.py` skips when MNE is absent, as in the Halo image.
