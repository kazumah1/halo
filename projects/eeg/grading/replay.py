"""Independent, sample-based EEG replay and binary scoring."""

import json
import math
from pathlib import Path

import numpy as np

from projects.eeg.contracts.erp_tools import EEGContractVersion
from projects.eeg.contracts.loading import load_signal
from projects.eeg.contracts.records import (
    Abstention,
    AnalysisPlan,
    ConditionEvidence,
    Evidence,
    Grade,
    PublicCase,
    Submission,
    VerifierSpec,
)

_REGISTRY = Path(__file__).parents[1] / "contracts" / "protocols.json"


def _channel_selection(case, plan, signal, channels):
    included, excluded = [], {}
    for channel in channels:
        if channel not in case.channel_names:
            excluded[channel] = "missing"
        elif plan.apply_supplied_flags and channel in case.bad_channels:
            excluded[channel] = "supplied_bad"
        else:
            values = signal[case.channel_names.index(channel)]
            finite = values[np.isfinite(values)]
            if finite.size < 2:
                excluded[channel] = "insufficient_observations"
            elif np.ptp(finite * 1e6) < 0.5:
                excluded[channel] = "global_flat"
            else:
                included.append(channel)
    return included, excluded


def _segment_rejection(case, plan, segment, start, end):
    if not np.isfinite(segment).all():
        return "nonfinite"
    ranges = np.ptp(segment * 1e6, axis=1)
    if np.any(ranges > 150):
        return "high_amplitude"
    if np.any(ranges < 0.5):
        return "local_flat"
    if plan.apply_supplied_flags and any(start < span.end and span.start < end for span in case.bad_spans):
        return "supplied_bad_span"
    return None


def _condition_replay(case, plan, signal, condition, window_samples, band):
    candidates, accepted, rejected, powers = [], [], {}, []
    tail = 0
    window = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(window_samples) / window_samples)
    normalization = 250 * np.sum(window**2)
    for span in case.spans:
        if case.condition_map.get(span.code) != condition:
            continue
        tail += (span.end - span.start) % window_samples
        for start in range(span.start, span.end - window_samples + 1, window_samples):
            end = start + window_samples
            window_id = f"{start}:{end}"
            candidates.append(window_id)
            segment = signal[:, start:end]
            reason = _segment_rejection(case, plan, segment, start, end)
            if reason is not None:
                rejected[window_id] = reason
                continue
            accepted.append(window_id)
            transform = np.fft.rfft((segment - segment.mean(axis=1, keepdims=True)) * window, axis=1)
            # Every selected bin is strictly between DC and Nyquist.
            psd = 2 * np.abs(transform[:, band[0] : band[1]]) ** 2 / normalization
            powers.append(float(psd.sum(axis=1).mean() * 0.5e12))
    evidence = ConditionEvidence(
        candidate_ids=candidates,
        accepted_ids=accepted,
        rejected=rejected,
        discarded_tail_samples=tail,
    )
    return evidence, powers


def replay_alpha(
    root: Path,
    case: PublicCase,
    plan: AnalysisPlan,
    plan_id: str | None,
    receipt_id: str,
) -> tuple[Evidence, dict[str, float]]:
    """Recompute spectral evidence and condition power from digest-checked samples."""
    if case.family != "alpha_compare" or plan.protocol_id != "alpha_welch_v0":
        raise ValueError("spectral replay requires alpha_welch_v0")
    protocol = json.loads(_REGISTRY.read_bytes())[plan.protocol_id]
    if plan.roi_profile not in protocol["roi_profiles"] or plan.minimum_count not in protocol["minimum_counts"]:
        raise ValueError("unsupported spectral profile or minimum count")
    if set(plan.contrast) != {"eyes_closed", "eyes_open"}:
        raise ValueError("spectral contrast must order eyes-closed and eyes-open")
    signal = load_signal(root, case)
    channels, minimum = protocol["roi_profiles"][plan.roi_profile]
    reason: Abstention | None = None
    included, excluded, conditions, values = [], {}, {}, {}
    if (
        case.channel_names is None
        or case.channel_types is None
        or not case.reference
        or case.condition_map is None
        or any(list(case.condition_map.values()).count(label) != 1 for label in plan.contrast)
        or any(span.code not in case.condition_map for span in case.spans)
    ):
        reason = "insufficient_metadata"
    elif case.condition_map != plan.condition_map:
        raise ValueError("committed condition mapping differs from recording metadata")
    else:
        included, excluded = _channel_selection(case, plan, signal, channels)
        if len(included) < minimum:
            reason = "insufficient_roi_channels"
        else:
            selected = signal[[case.channel_names.index(channel) for channel in included]]
            for label in plan.contrast:
                evidence, powers = _condition_replay(
                    case, plan, selected, label, protocol["window_samples"], protocol["band_bins"]
                )
                conditions[label] = evidence
                if len(powers) < plan.minimum_count or 2 * len(powers) < len(evidence.candidate_ids):
                    reason = "insufficient_clean_windows"
                else:
                    values[label] = float(np.mean(powers))
            if reason is None and min(values.values()) < 1e-6:
                reason = "unresolvable_band_power"
    return Evidence(
        task_id=case.task_id,
        input_digest=case.input_digest,
        plan_id=plan_id,
        receipt_id=receipt_id,
        eligible_channels=included,
        excluded_channels=excluded,
        conditions=conditions,
        abstention_reason=reason,
    ), values if reason is None else {}


def flags_match_for_grading(
    case: PublicCase, actual: bool, required: bool, contract_version: EEGContractVersion
) -> bool:
    """Beginning with v1, either setting is valid when no acquisition flags exist."""
    return actual == required or (contract_version != "v0" and not (case.bad_channels or case.bad_spans))


def _replay_erp_condition(case, plan, signal, label, protocol):
    before, after = protocol["epoch_offsets"]
    base_start, base_stop = protocol["baseline_offsets"]
    mean_start, mean_stop = protocol["measurement_offsets"]
    candidates, accepted, rejected, amplitudes = [], [], {}, []
    for event in case.events:
        if case.condition_map.get(event.code) != label:
            continue
        candidates.append(event.event_id)
        onset = event.sample
        start, stop = onset + before, onset + after
        if start < 0 or stop > signal.shape[1]:
            reason = "incomplete"
        else:
            reason = _segment_rejection(case, plan, signal[:, start:stop], start, stop)
        if reason is not None:
            rejected[event.event_id] = reason
            continue
        accepted.append(event.event_id)
        baseline = signal[:, onset + base_start : onset + base_stop].mean(axis=1)
        response = signal[:, onset + mean_start : onset + mean_stop].mean(axis=1)
        amplitudes.append(float(np.mean(response - baseline)))
    summary = ConditionEvidence(candidate_ids=candidates, accepted_ids=accepted, rejected=rejected)
    return summary, amplitudes


def replay_erp(
    root: Path,
    case: PublicCase,
    plan: AnalysisPlan,
    plan_id: str | None,
    receipt_id: str,
) -> tuple[Evidence, dict[str, float]]:
    """Reopen the saved signal and replay both trial selection and mean amplitudes."""
    if case.family != "erp_mean_contrast" or plan.protocol_id != "erp_mean_v0":
        raise ValueError("ERP replay requires erp_mean_v0")
    protocol = json.loads(_REGISTRY.read_bytes())[plan.protocol_id]
    if plan.roi_profile not in protocol["roi_profiles"] or plan.minimum_count not in protocol["minimum_counts"]:
        raise ValueError("unsupported ERP profile or minimum count")
    if set(plan.contrast) != {"target", "standard"}:
        raise ValueError("ERP contrast must order target and standard")

    signal = load_signal(root, case)
    reason: Abstention | None = None
    included, excluded, conditions, values = [], {}, {}, {}
    if (
        case.channel_names is None
        or case.channel_types is None
        or not case.reference
        or case.condition_map is None
        or any(list(case.condition_map.values()).count(label) != 1 for label in plan.contrast)
        or any(span.code not in case.condition_map for span in case.spans)
    ):
        reason = "insufficient_metadata"
    elif case.condition_map != plan.condition_map:
        raise ValueError("committed condition mapping differs from recording metadata")
    else:
        channels, minimum = protocol["roi_profiles"][plan.roi_profile]
        included, excluded = _channel_selection(case, plan, signal, channels)
        if len(included) < minimum:
            reason = "insufficient_roi_channels"
        else:
            selected = signal[[case.channel_names.index(channel) for channel in included]]
            for label in plan.contrast:
                summary, amplitudes = _replay_erp_condition(case, plan, selected, label, protocol)
                conditions[label] = summary
                if len(amplitudes) < plan.minimum_count or 2 * len(amplitudes) < len(summary.candidate_ids):
                    reason = "insufficient_clean_trials"
                else:
                    values[label] = float(np.mean(amplitudes) * 1e6)
    return Evidence(
        task_id=case.task_id,
        input_digest=case.input_digest,
        plan_id=plan_id,
        receipt_id=receipt_id,
        eligible_channels=included,
        excluded_channels=excluded,
        conditions=conditions,
        abstention_reason=reason,
    ), values if reason is None else {}


def grade_submission(
    root: Path,
    case: PublicCase,
    verifier: VerifierSpec,
    plan: AnalysisPlan | None,
    submission: Submission | None,
    evidence: Evidence | None,
    *,
    contract_version: EEGContractVersion = "v0",
) -> Grade:
    """Score one submission against trusted execution evidence and replay."""
    if submission is None or evidence is None:
        return Grade(success=False, reward=0, reason="missing_submission_or_evidence")
    if (verifier.task_id, verifier.input_digest, verifier.registry_version) != (
        case.task_id,
        case.input_digest,
        case.registry_version,
    ):
        return Grade(success=False, reward=0, reason="verifier_identity")
    required = verifier.required_plan
    if plan is not None and plan != required:
        flags_match = flags_match_for_grading(
            case, plan.apply_supplied_flags, required.apply_supplied_flags, contract_version
        )
        if (
            not flags_match
            or plan.model_copy(update={"apply_supplied_flags": required.apply_supplied_flags}) != required
        ):
            return Grade(success=False, reward=0, reason="incorrect_plan")
    if (submission.task_id, submission.plan_id, submission.receipt_id) != (
        case.task_id,
        evidence.plan_id,
        evidence.receipt_id,
    ):
        return Grade(success=False, reward=0, reason="submission_identity")
    if (plan is None) != (evidence.plan_id is None):
        return Grade(success=False, reward=0, reason="missing_plan")
    erp = case.family == "erp_mean_contrast"
    replay = replay_erp if erp else replay_alpha
    expected, values = replay(
        root,
        case,
        verifier.required_plan,
        evidence.plan_id,
        evidence.receipt_id,
    )
    if evidence != expected:
        return Grade(success=False, reward=0, reason="evidence_mismatch")
    if expected.abstention_reason is not None:
        success = (
            submission.status == "abstain"
            and submission.abstention_reason == expected.abstention_reason
            and submission.condition_labels in ([], verifier.required_plan.contrast)
            and all(
                value is None
                for value in (
                    submission.condition_values,
                    submission.condition_unit,
                    submission.contrast_value,
                    submission.contrast_unit,
                    submission.direction,
                )
            )
        )
    else:
        labels = verifier.required_plan.contrast
        contrast = (
            values[labels[0]] - values[labels[1]] if erp else 10 * math.log10(values[labels[0]] / values[labels[1]])
        )
        direction = "first_higher" if contrast > 0.1 else "second_higher" if contrast < -0.1 else "within_resolution"
        reported = submission.condition_values
        success = (
            plan is not None
            and submission.status == "ok"
            and submission.abstention_reason is None
            and submission.condition_labels == labels
            and submission.condition_unit == ("uV" if erp else "uV2")
            and submission.contrast_unit == ("uV" if erp else "dB")
            and submission.direction == direction
            and reported is not None
            and reported.keys() == values.keys()
            and all(
                abs(reported[label] - value) <= (0.001 if erp else 1e-4 + 1e-4 * abs(value))
                for label, value in values.items()
            )
            and submission.contrast_value is not None
            and abs(submission.contrast_value - contrast) <= 0.001
        )
    return Grade(success=success, reward=int(success), reason="accepted" if success else "invalid_result")
