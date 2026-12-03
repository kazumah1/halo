"""Policy-facing EEG quality checks and measurements."""

import numpy as np
from scipy import signal as scipy_signal

from projects.eeg.contracts.records import Abstention, AnalysisPlan, ConditionEvidence, PublicCase


def inspect_alpha_qc(case: PublicCase, signal: np.ndarray, channels, minimum, apply_flags):
    return _inspect_roi(case, signal, channels, minimum, apply_flags, ("eyes_closed", "eyes_open"))


def inspect_erp_qc(case: PublicCase, signal: np.ndarray, channels, minimum, apply_flags):
    return _inspect_roi(case, signal, channels, minimum, apply_flags, ("target", "standard"))


def _inspect_roi(case: PublicCase, signal: np.ndarray, channels, minimum, apply_flags, required_labels):
    """Resolve public metadata and determine which ROI channels can be used."""
    labels = list((case.condition_map or {}).values())
    if (
        case.channel_names is None
        or case.channel_types is None
        or not case.reference
        or any(labels.count(label) != 1 for label in required_labels)
        or any(span.code not in case.condition_map for span in case.spans)
    ):
        return [], {}, "insufficient_metadata"

    eligible, excluded = [], {}
    for name in channels:
        if name not in case.channel_names:
            excluded[name] = "missing"
            continue
        if apply_flags and name in case.bad_channels:
            excluded[name] = "supplied_bad"
            continue
        trace = signal[case.channel_names.index(name)]
        finite = trace[np.isfinite(trace)] * 1e6
        if finite.size < 2:
            excluded[name] = "insufficient_observations"
        elif np.max(finite) - np.min(finite) < 0.5:
            excluded[name] = "global_flat"
        else:
            eligible.append(name)
    return eligible, excluded, "insufficient_roi_channels" if len(eligible) < minimum else None


def _reject_segment(case: PublicCase, plan: AnalysisPlan, chunk: np.ndarray, start: int, end: int):
    if not np.isfinite(chunk).all():
        return "nonfinite"
    uv = chunk * 1e6
    ranges = uv.max(axis=1) - uv.min(axis=1)
    if ranges.max() > 150:
        return "high_amplitude"
    if ranges.min() < 0.5:
        return "local_flat"
    if plan.apply_supplied_flags and any(bad.start < end and bad.end > start for bad in case.bad_spans):
        return "supplied_bad_span"
    return None


def measure_alpha(case: PublicCase, plan: AnalysisPlan, signal: np.ndarray, eligible, protocol):
    """Return per-condition selections, power, and any scientific abstention."""
    window_size = protocol["window_samples"]
    first_bin, after_band = protocol["band_bins"]
    roi = signal[[case.channel_names.index(name) for name in eligible]]
    evidence, powers = {}, {}
    reason: Abstention | None = None
    for condition in plan.contrast:
        windows, rejected, candidates, accepted = [], {}, [], []
        discarded = 0
        for span in case.spans:
            if plan.condition_map[span.code] != condition:
                continue
            count, tail = divmod(span.end - span.start, window_size)
            discarded += tail
            for index in range(count):
                start = span.start + index * window_size
                end = start + window_size
                window_id = f"{start}:{end}"
                candidates.append(window_id)
                chunk = roi[:, start:end]
                rejection = _reject_segment(case, plan, chunk, start, end)
                if rejection:
                    rejected[window_id] = rejection
                else:
                    accepted.append(window_id)
                    windows.append(chunk)
        evidence[condition] = ConditionEvidence(
            candidate_ids=candidates,
            accepted_ids=accepted,
            rejected=rejected,
            discarded_tail_samples=discarded,
        )
        if len(windows) < plan.minimum_count or 2 * len(windows) < len(candidates):
            reason = "insufficient_clean_windows"
            continue
        _, density = scipy_signal.periodogram(
            np.stack(windows),
            fs=case.sampling_rate,
            window="hamming",
            detrend="constant",
            scaling="density",
            axis=-1,
        )
        powers[condition] = float(density[..., first_bin:after_band].sum(axis=-1).mean() * 0.5e12)
    if reason is None and min(powers.values()) < 1e-6:
        reason = "unresolvable_band_power"
    return evidence, powers if reason is None else {}, reason


def measure_erp(case: PublicCase, plan: AnalysisPlan, signal: np.ndarray, eligible, protocol):
    """Reject whole epochs before subtracting each channel's prestimulus mean."""
    start_offset, end_offset = protocol["epoch_offsets"]
    base_start, base_end = [offset - start_offset for offset in protocol["baseline_offsets"]]
    mean_start, mean_end = [offset - start_offset for offset in protocol["measurement_offsets"]]
    roi = signal[[case.channel_names.index(name) for name in eligible]]
    evidence, means = {}, {}
    reason: Abstention | None = None
    for condition in plan.contrast:
        candidates, accepted, epochs, rejected = [], [], [], {}
        for event in case.events:
            if plan.condition_map.get(event.code) != condition:
                continue
            candidates.append(event.event_id)
            start, end = event.sample + start_offset, event.sample + end_offset
            if start < 0 or end > signal.shape[1]:
                rejected[event.event_id] = "incomplete"
                continue
            epoch = roi[:, start:end]
            rejection = _reject_segment(case, plan, epoch, start, end)
            if rejection:
                rejected[event.event_id] = rejection
            else:
                accepted.append(event.event_id)
                epochs.append(epoch)
        evidence[condition] = ConditionEvidence(candidate_ids=candidates, accepted_ids=accepted, rejected=rejected)
        if len(accepted) < plan.minimum_count or 2 * len(accepted) < len(candidates):
            reason = "insufficient_clean_trials"
            continue
        trials = np.stack(epochs)
        baselines = trials[..., base_start:base_end].mean(axis=-1, keepdims=True)
        means[condition] = float((trials[..., mean_start:mean_end] - baselines).mean() * 1e6)
    return evidence, means if reason is None else {}, reason
