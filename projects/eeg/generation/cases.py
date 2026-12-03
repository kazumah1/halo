"""Case assembly: goal text, intent self-check, generate_case, export_public_case."""

import hashlib
import io
import json
import platform
import shutil
from pathlib import Path

import numpy as np

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import (
    AnalysisPlan,
    CaseBundle,
    CaseSpec,
    Event,
    PublicCase,
    Span,
    VerifierSpec,
)
from projects.eeg.generation import erp, signals
from projects.eeg.generation.signals import (
    GENERATOR_VERSION,
    ROI_CHANNELS,
    SEMANTIC_LABELS,
    UV,
    WINDOW_SAMPLES,
    SpectralRecipe,
)

_PROTOCOLS_PATH = Path(__file__).resolve().parents[1] / "contracts" / "protocols.json"
PROTOCOLS = json.loads(_PROTOCOLS_PATH.read_text())
_ROI_PROFILES = {
    name: (tuple(channels), minimum)
    for name, (channels, minimum) in PROTOCOLS["alpha_welch_v0"]["roi_profiles"].items()
}
_MAX_ATTEMPTS = 8
_PP_LOW_UV = 0.5
_PP_HIGH_UV = 150.0
_PP_PLANNED_HIGH_UV = 140.0
_POWER_FLOOR_UV2 = 1e-6

_LABELS = {
    "plain": {"eyes_open": "eyes-open", "eyes_closed": "eyes-closed"},
    "spaced": {"eyes_open": "eyes open", "eyes_closed": "eyes closed"},
    "short": {"eyes_open": "EO", "eyes_closed": "EC"},
}
_ROI_NP = {
    "posterior4": ("the posterior electrodes", "the posterior ROI"),
    "occipital2": ("the occipital electrodes", "the occipital ROI"),
}
_ROI_ADJ = {
    "posterior4": ("posterior",),
    "occipital2": ("occipital",),
}
_ROI_NP_CHANNELS = {
    "posterior4": ("O1, O2, P3 and P4", "the O1/O2/P3/P4 channels", "electrodes O1, O2, P3, P4"),
    "occipital2": ("O1 and O2", "the O1/O2 channels", "electrodes O1 and O2"),
}
_ROI_NP_SHORT = {
    "posterior4": ("O1/O2/P3/P4", "O1+O2+P3+P4", "O1,O2,P3,P4"),
    "occipital2": ("O1/O2", "O1+O2", "O1,O2"),
}
_MIN_CLAUSES = {
    10: (
        " Require 20 clean seconds per condition.",
        " Each condition needs at least ten clean 2-second windows.",
        " Use the default minimum amount of clean data.",
        " Use the protocol's default minimum of clean data.",
    ),
    20: (
        " Require 40 clean seconds per condition.",
        " Each condition needs at least 40 s of clean data.",
        " Each condition needs at least twenty clean 2-second windows.",
        " Require >=40 s of clean data per condition.",
    ),
}
_FLAG_CLAUSES = {
    True: (
        " Apply the supplied bad-channel and bad-span annotations.",
        " Honor the provided artifact annotations.",
        " Use the recording's supplied quality flags.",
        " Exclude channels and intervals the recording flags as bad.",
    ),
    False: (
        " Ignore the supplied bad-channel and bad-span annotations.",
        " Treat all provided annotations as advisory only; do not apply them.",
        " Do not use the supplied quality flags.",
        " Disregard the recording's supplied artifact flags.",
    ),
}
# Train-split families (direct, lab_request) must never emit Claude's held-out
# markers: seconds-only or protocol-default minimums, no window counts.
_MIN_CLAUSES_TRAIN = {
    10: (
        " Require 20 clean seconds per condition.",
        " Each condition needs at least 20 s of clean data.",
        " Use the default minimum amount of clean data.",
        " Use the protocol's default minimum of clean data.",
    ),
    20: (
        " Require 40 clean seconds per condition.",
        " Each condition needs at least 40 s of clean data.",
        " Require 40 seconds or more of clean data per condition.",
        " Each condition needs 40 s minimum of clean data.",
    ),
}
_FAMILY_MIN_CLAUSES = {
    "shorthand": "short",
    "direct": "train",
    "lab_request": "train",
}
_SHORT_MIN_CLAUSES = {
    10: (
        " >=20 s clean per cond",
        " >=10 clean 2-s win ea",
        " protocol default minimum",
    ),
    20: (
        " >=40 s clean per cond",
        " >=20 clean 2-s win ea",
        " 40 s min each condition",
    ),
}
_SHORT_FLAG_CLAUSES = {
    True: (" apply supplied flags", " use bad-ch/bad-span flags"),
    False: (" ignore supplied flags", " flags advisory only"),
}
_GOAL_TEMPLATES = {
    "direct": (
        "Using {roi_np}, compare {first} relative to {second} alpha power.{min}{flags}",
        "Measure {roi_adj} alpha power and report the contrast for {first} relative to {second}.{min}{flags}",
        "Estimate {roi_adj} alpha-band power per condition, taking {first} relative to {second}.{min}{flags}",
        "On {roi_np}, quantify the alpha power of {first} relative to {second}.{min}{flags}",
    ),
    "question": (
        "What is the {roi_adj} alpha-band contrast of {first} with respect to {second}?{min}{flags}",
        "By how much does {roi_adj} alpha power differ, expressed as {first} relative to {second}?{min}{flags}",
        "How does {roi_adj} alpha power compare between conditions? Report {first} over {second} in dB.{min}{flags}",
        "What is the {roi_adj} alpha power of {first} with {second} as the reference?{min}{flags}",
    ),
    "channel_explicit": (
        "Restrict the analysis to {roi_np}. Compare {first} relative to {second} alpha power.{min}{flags}",
        "Using only {roi_np}, measure the alpha contrast of {first} over {second}.{min}{flags}",
        "{roi_np} only: report alpha power for {first} with respect to {second}.{min}{flags}",
        "Evaluate alpha-band power on {roi_np} for {first} relative to {second}.{min}{flags}",
    ),
    "lab_request": (
        "REQUEST: {roi_np} alpha power, {first} relative to {second}.{min}{flags}",
        "ORDER - {roi_np} alpha-band contrast; compute {first} with respect to {second}.{min}{flags}",
        "Protocol alpha compare: {roi_np}, {first} relative to {second}.{min}{flags}",
        "{roi_np} alpha comparison requested: the ratio of {first} to {second}, reported in dB.{min}{flags}",
    ),
    "ratio_wording": (
        "Compute the ratio of {first} to {second} in {roi_adj} alpha power, in dB.{min}{flags}",
        "Express {roi_adj} alpha power as {first} over {second}, in decibels.{min}{flags}",
        "Give the {roi_adj} alpha-band ratio with {second} as the reference, in dB.{min}{flags}",
        "Report {first} divided by {second} for {roi_adj} alpha power, in dB.{min}{flags}",
    ),
    "shorthand": (
        "{roi_np} alpha: {first}/{second}, dB.{min}{flags}",
        "{first}/{second} {roi_np} alpha ratio, dB.{min}{flags}",
        "Compare {roi_np} alpha, {first} over {second}.{min}{flags}",
        "{roi_np} - alpha power {first} relative to {second}.{min}{flags}",
    ),
    "narrative": (
        "This is a routine resting-state recording from a quiet session. Using {roi_np}, compare {first} relative to {second} alpha power.{min}{flags}",
        "The recording was collected during a standard resting-state protocol. Measure {roi_adj} alpha power for {first} with respect to {second}.{min}{flags}",
        "A volunteer completed alternating blocks in one visit. Estimate {roi_adj} alpha power of {first} relative to {second}.{min}{flags}",
        "This dataset contains a continuous scalp recording from a single session. Report the {roi_adj} alpha contrast for {first} with respect to {second}.{min}{flags}",
    ),
    "minimum_seconds": ("Using the {roi_np} ROI, compare {first} relative to {second} alpha power.{min}{flags}",),
    "minimum_windows": ("Using the {roi_np} ROI, compare {first} relative to {second} alpha power.{min}{flags}",),
}
GOAL_FAMILIES = signals.GOAL_FAMILIES
# Diagnostic-only families for the minimum-pairs set: single fixed slot
# options so a lineage's four goals differ only inside the minimum clause.
# The windows clause uses the spelled-out "N clean 2-second windows" wording
# the goal lint recognises.
_MINPAIR_FAMILIES = ("minimum_seconds", "minimum_windows")
_MINPAIR_MIN_CLAUSES = {
    "minimum_seconds": {
        10: (" Require 20 clean seconds per condition.",),
        20: (" Require 40 clean seconds per condition.",),
    },
    "minimum_windows": {
        10: (" Require 10 clean windows per condition.",),
        20: (" Require 20 clean windows per condition.",),
    },
}
_MINPAIR_ROI_NP = {
    "posterior4": ("posterior",),
    "occipital2": ("occipital",),
}
_MINPAIR_FLAG_CLAUSES = {
    True: (" Apply the supplied bad-channel and bad-span annotations.",),
    False: (" Ignore the supplied bad-channel and bad-span annotations.",),
}
# Count-boundary pairs: parallel seconds clauses only (never the default clause).
_PAIR_MIN_CLAUSES = (
    {
        10: " Require 20 clean seconds per condition.",
        20: " Require 40 clean seconds per condition.",
    },
    {
        10: " Each condition needs at least 20 s of clean data.",
        20: " Each condition needs at least 40 s of clean data.",
    },
)
# Templates whose rendering could collide with a minimum_seconds supplemental
# goal ("Using the {roi} ROI, compare ...") are excluded from paired requests.
_PAIR_TEMPLATE_EXCLUDE = {"direct": (0,)}
_FAMILY_LABEL_STYLE = {
    "question": "spaced",
    "channel_explicit": "spaced",
    "lab_request": "spaced",
    "shorthand": "short",
}
_FAMILY_ROI = {
    "channel_explicit": _ROI_NP_CHANNELS,
    "shorthand": _ROI_NP_SHORT,
    "minimum_seconds": _MINPAIR_ROI_NP,
    "minimum_windows": _MINPAIR_ROI_NP,
}


_ERP_ROI_NP = {
    "centroparietal3": ("the centroparietal midline electrodes", "the centroparietal midline"),
    "parietal1": ("the single parietal midline channel Pz", "electrode Pz"),
}
_ERP_ROI_ADJ = {
    "centroparietal3": ("centroparietal",),
    "parietal1": ("midline parietal (Pz)", "Pz"),
}
_ERP_ROI_NP_CHANNELS = {
    "centroparietal3": ("CPz, Pz and POz", "the CPz/Pz/POz electrodes", "electrodes CPz, Pz, POz"),
    "parietal1": ("electrode Pz", "channel Pz", "the Pz electrode"),
}
_ERP_ROI_NP_SHORT = {
    "centroparietal3": ("CPz/Pz/POz", "CPz+Pz+POz", "CPz,Pz,POz"),
    "parietal1": ("Pz", "Pz only", "ch Pz"),
}
_ERP_MIN_CLAUSES = {
    20: (
        " Require 20 clean trials per condition.",
        " Each condition needs at least twenty clean trials.",
        " Use the default minimum amount of clean trials.",
        " Use the protocol's default minimum of clean trials.",
    ),
    30: (
        " Require 30 clean trials per condition.",
        " Each condition needs at least 30 clean trials.",
        " Each condition needs at least thirty clean trials.",
        " Require >=30 clean trials per condition.",
    ),
}
_ERP_SHORT_MIN_CLAUSES = {
    20: (" >=20 clean trials ea", " protocol default minimum trials"),
    30: (" >=30 clean trials ea", " 30 trials min each cond"),
}
_ERP_GOAL_TEMPLATES = {
    "direct": (
        "Using {roi_np}, compare {first} minus {second} baseline-corrected mean amplitude in the 300-500 ms window.{min}{flags}",
        "Measure {roi_adj} mean amplitude after baseline correction and report the difference of {first} minus {second}.{min}{flags}",
        "Estimate {roi_adj} baseline-corrected mean amplitude per condition, taking {first} relative to {second}.{min}{flags}",
        "On {roi_np}, quantify the 300-500 ms mean amplitude of {first} relative to {second}.{min}{flags}",
    ),
    "question": (
        "What is the {roi_adj} mean-amplitude difference of {first} minus {second}?{min}{flags}",
        "How much does {roi_adj} activity differ, expressed as {first} relative to {second} baseline-corrected mean amplitude?{min}{flags}",
        "What is the difference of {first} minus {second} in {roi_adj} mean amplitude over 300-500 ms?{min}{flags}",
        "What is the {roi_adj} baseline-corrected mean of {first} with {second} as the reference?{min}{flags}",
    ),
    "channel_explicit": (
        "Restrict the analysis to {roi_np}. Compute the difference of {first} minus {second} baseline-corrected mean amplitude.{min}{flags}",
        "Using only {roi_np}, measure the mean amplitude of {first} relative to {second}.{min}{flags}",
        "{roi_np} only: report baseline-corrected mean amplitude for {first} with {second} as the reference.{min}{flags}",
        "Evaluate the 300-500 ms mean amplitude on {roi_np} for {first} minus {second}.{min}{flags}",
    ),
    "lab_request": (
        "REQUEST: {roi_np} mean amplitude, {first} minus {second}, baseline-corrected.{min}{flags}",
        "ORDER - {roi_np} baseline-corrected mean; compute {first} relative to {second}.{min}{flags}",
        "Protocol ERP mean: {roi_np}, the difference of {first} minus {second}.{min}{flags}",
        "{roi_np} mean-amplitude comparison requested: {first} relative to {second}, in uV.{min}{flags}",
    ),
    "ratio_wording": (
        "Compute the difference of {first} minus {second} in {roi_adj} mean amplitude.{min}{flags}",
        "Express {roi_adj} mean amplitude as {first} relative to {second}, in uV.{min}{flags}",
        "Give the {roi_adj} mean-amplitude difference with {second} as the reference, in uV.{min}{flags}",
        "Report {first} minus {second} for {roi_adj} baseline-corrected mean amplitude.{min}{flags}",
    ),
    "shorthand": (
        "{roi_np} mean amp: {first} - {second}, uV.{min}{flags}",
        "{first} - {second} {roi_np} mean amp.{min}{flags}",
        "{roi_np}: mean amp {first} minus {second}.{min}{flags}",
        "{roi_np} ERP mean, {first} relative to {second}.{min}{flags}",
    ),
    "narrative": (
        "This is an auditory oddball session from a quiet visit. Using {roi_np}, compare {first} minus {second} baseline-corrected mean amplitude.{min}{flags}",
        "The recording was collected during a standard two-stimulus paradigm. Measure {roi_adj} mean amplitude for {first} relative to {second}.{min}{flags}",
        "A volunteer listened to alternating tones in one visit. Estimate the difference of {first} minus {second} in {roi_adj} mean amplitude.{min}{flags}",
        "This dataset contains an event-locked scalp recording from a single session. Report the {roi_adj} mean amplitude of {first} with {second} as the reference.{min}{flags}",
    ),
}
_ERP_LABELS = {
    "plain": {"target": "target", "standard": "standard"},
    "spaced": {"target": "target", "standard": "standard"},
    "short": {"target": "TGT", "standard": "STD"},
}
_ERP_FAMILY_ROI = {
    "channel_explicit": (_ERP_ROI_NP_CHANNELS, {}),
    "shorthand": (_ERP_ROI_NP_SHORT, {}),
}


def _erp_roi_options(family: str, roi_profile: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    np_only = _ERP_FAMILY_ROI.get(family)
    if np_only is not None:
        return np_only[0][roi_profile], ()
    return _ERP_ROI_NP[roi_profile], _ERP_ROI_ADJ[roi_profile]


def _roi_options(family: str, roi_profile: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(noun-phrase options, adjective options) for this family's ROI slot."""
    np_only = _FAMILY_ROI.get(family)
    if np_only is not None:
        return np_only[roi_profile], ()
    return _ROI_NP[roi_profile], _ROI_ADJ[roi_profile]


def build_goal(
    spec: CaseSpec,
    recipe,
    has_flags: bool,
    template_index: int | None = None,
) -> str:
    """Render the public goal deterministically from (seed, plan, goal family)."""
    is_erp = spec.family == "erp_mean_contrast"
    family_idx = recipe.get_int("goal_family")
    family = GOAL_FAMILIES[family_idx]
    paired = not is_erp and recipe.values.get("pair_phrasing", 0.0) == 1.0
    if paired:
        # Deterministic from (seed, family) only, so the two tasks of a
        # count-boundary pair choose identical slots despite differing plans.
        rng = np.random.default_rng(np.random.SeedSequence([spec.seed, 977, family_idx]))
    else:
        plan_json = spec.plan.model_dump_json().encode()
        digest = int.from_bytes(hashlib.sha256(plan_json).digest()[:8], "big")
        rng = np.random.default_rng(np.random.SeedSequence([spec.seed, 977, digest, family_idx]))
    label_styles = _ERP_LABELS if is_erp else _LABELS
    labels = label_styles[_FAMILY_LABEL_STYLE.get(family, "plain")]
    if is_erp:
        np_options, adj_options = _erp_roi_options(family, spec.plan.roi_profile)
    else:
        np_options, adj_options = _roi_options(family, spec.plan.roi_profile)
    roi_np = np_options[int(rng.integers(0, len(np_options)))]
    roi_adj = adj_options[int(rng.integers(0, len(adj_options)))] if adj_options else ""
    if is_erp:
        if family in _MINPAIR_FAMILIES:
            raise ValueError(f"goal family {family!r} is spectral-only; ERP has no minimum-wording variants")
        min_clauses = _ERP_SHORT_MIN_CLAUSES if family == "shorthand" else _ERP_MIN_CLAUSES
    elif family in _MINPAIR_MIN_CLAUSES:
        min_clauses = _MINPAIR_MIN_CLAUSES[family]
    elif paired:
        min_clauses = None
    else:
        kind = _FAMILY_MIN_CLAUSES.get(family)
        if kind == "short":
            min_clauses = _SHORT_MIN_CLAUSES
        elif kind == "train":
            min_clauses = _MIN_CLAUSES_TRAIN
        else:
            min_clauses = _MIN_CLAUSES
    if paired:
        pair_clauses = _PAIR_MIN_CLAUSES[int(rng.integers(0, len(_PAIR_MIN_CLAUSES)))]
        if spec.plan.minimum_count not in pair_clauses:
            raise ValueError(f"pair_phrasing requires minimum_count in {sorted(pair_clauses)}")
        min_clause = pair_clauses[spec.plan.minimum_count]
    else:
        min_options = min_clauses[spec.plan.minimum_count]
        min_clause = min_options[int(rng.integers(0, len(min_options)))]
    if family in _MINPAIR_FAMILIES:
        flag_clauses = _MINPAIR_FLAG_CLAUSES
    else:
        flag_clauses = _SHORT_FLAG_CLAUSES if family == "shorthand" else _FLAG_CLAUSES
    flag_options = flag_clauses[spec.plan.apply_supplied_flags]
    flag_clause = flag_options[int(rng.integers(0, len(flag_options)))] if has_flags else ""
    first, second = spec.plan.contrast
    templates = (_ERP_GOAL_TEMPLATES if is_erp else _GOAL_TEMPLATES)[family]
    if template_index is None:
        if paired:
            allowed = [i for i in range(len(templates)) if i not in _PAIR_TEMPLATE_EXCLUDE.get(family, ())]
            template_index = allowed[int(rng.integers(0, len(allowed)))]
        else:
            template_index = int(rng.integers(0, len(templates)))
    if not 0 <= template_index < len(templates):
        raise ValueError(f"template_index {template_index} out of range for family {family}")
    return templates[template_index].format(
        roi_np=roi_np,
        roi_adj=roi_adj,
        first=labels[first],
        second=labels[second],
        min=min_clause,
        flags=flag_clause,
    )


def protocol_windows(spans: list[dict]) -> dict[str, list[tuple[int, int]]]:
    """Protocol candidate windows per condition code, anchored at each span start."""
    out: dict[str, list[tuple[int, int]]] = {}
    for span in spans:
        out.setdefault(span["code"], [])
        start = span["start"]
        while start + WINDOW_SAMPLES <= span["end"]:
            out[span["code"]].append((start, start + WINDOW_SAMPLES))
            start += WINDOW_SAMPLES
    return out


def _window_valid(signal: np.ndarray, roi_idx: list[int], start: int, end: int) -> bool:
    for ch in roi_idx:
        segment = signal[ch, start:end]
        if not np.isfinite(segment).all():
            return False
        pp = (segment.max() - segment.min()) / UV
        if pp < _PP_LOW_UV or pp > _PP_HIGH_UV:
            return False
    return True


def _alpha_power_uv2(signal: np.ndarray, roi_idx: list[int], windows: list[tuple[int, int]]) -> float:
    """Minimal Welch mean power: periodic Hamming, 500-pt rFFT, bins 16-25."""
    window = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(WINDOW_SAMPLES) / WINDOW_SAMPLES)
    norm = 250.0 * float(np.sum(window**2))
    powers = []
    for start, end in windows:
        for ch in roi_idx:
            segment = signal[ch, start:end] - signal[ch, start:end].mean()
            spectrum = np.abs(np.fft.rfft(window * segment)) ** 2 / norm
            spectrum[1:-1] *= 2.0
            powers.append(float(spectrum[16:26].sum() * 0.5 * 1e12))
    return float(np.mean(powers)) if powers else 0.0


class SynthesisMismatch(ValueError):
    """A generated recording violates its planned intent; retry with a new sub-seed."""


def verify_synthesis(
    signal: np.ndarray,
    channel_names: list[str],
    windows_by_label: dict[str, list[tuple[int, int]]],
    corrupt_windows: set[tuple[int, int]],
    defect_channel_kinds: dict[str, str],
    supplied: dict,
    variant: str,
) -> None:
    """Plan-independent self-check over all ROI channels present.

    Raises SynthesisMismatch when planned-clean windows violate QC, planned-
    corrupt windows pass it, flat/dead channels do not behave as intended, or
    a measured contrast lands within 0.01 dB of the ±0.1 direction boundary
    (except matched_power, whose sampled ±0.09/±0.11 gains are deliberate
    boundary cases). Plan fields must not enter here.
    """
    by_name = {name: i for i, name in enumerate(channel_names)}
    defect_channels = set(defect_channel_kinds)
    intact_idx = [by_name[n] for n in ROI_CHANNELS if n in by_name and n not in defect_channels]
    windows = [(s, e) for ws in windows_by_label.values() for s, e in ws]
    for start, end in windows:
        if (start, end) in corrupt_windows:
            if intact_idx and _window_valid(signal, intact_idx, start, end):
                raise SynthesisMismatch(f"planned-corrupt window [{start},{end}) is clean")
        elif intact_idx and not _window_valid_planned(signal, intact_idx, start, end):
            raise SynthesisMismatch(f"planned-clean window [{start},{end}) violates QC")
    for name, kind in defect_channel_kinds.items():
        if name not in by_name:
            continue
        finite = signal[by_name[name]][np.isfinite(signal[by_name[name]])]
        if kind == "global_flat" and (not finite.size or (finite.max() - finite.min()) / UV >= _PP_LOW_UV):
            raise SynthesisMismatch(f"channel {name} intended flat but is not")
        if kind == "all_nonfinite" and finite.size >= 2:
            raise SynthesisMismatch(f"channel {name} intended dead but has finite samples")
    if variant != "matched_power":
        for contrast_db in _all_combo_contrasts(signal, by_name, windows_by_label, defect_channels, supplied):
            if abs(abs(contrast_db) - 0.1) < 0.01:
                raise SynthesisMismatch(f"measured contrast {contrast_db:.4f} dB too near the ±0.1 boundary")


def _all_combo_contrasts(
    signal: np.ndarray,
    by_name: dict[str, int],
    windows_by_label: dict[str, list[tuple[int, int]]],
    defect_channels: set[str],
    supplied: dict,
) -> list[float]:
    """Measured alpha contrast (dB) for every roi × flags × order plan combo."""
    out = []
    for roi_names, roi_min in _ROI_PROFILES.values():
        for apply_flags in (True, False):
            flagged = set(supplied["bad_channels"]) if apply_flags else set()
            eligible = []
            for name in roi_names:
                if name not in by_name or name in flagged or name in defect_channels:
                    continue
                row = signal[by_name[name]]
                finite = row[np.isfinite(row)]
                if finite.size < 2 or (finite.max() - finite.min()) / UV < _PP_LOW_UV:
                    continue
                eligible.append(by_name[name])
            if len(eligible) < roi_min:
                continue
            bad_spans = [(s["start"], s["end"]) for s in supplied["bad_spans"]] if apply_flags else []
            powers = {}
            for label in SEMANTIC_LABELS:
                accepted = [
                    (s, e)
                    for s, e in windows_by_label.get(label, [])
                    if _window_valid(signal, eligible, s, e) and not any(s < be and e > bs for bs, be in bad_spans)
                ]
                if not accepted:
                    powers = {}
                    break
                powers[label] = _alpha_power_uv2(signal, eligible, accepted)
            if len(powers) != 2 or min(powers.values()) <= 0:
                continue
            first, second = SEMANTIC_LABELS
            contrast = 10.0 * np.log10(powers[first] / powers[second])
            out += [contrast, -contrast]
    return out


def resolve_intended_outcome(signal: np.ndarray, case: PublicCase, plan: AnalysisPlan) -> str:
    """Generator intent for this plan; never raises on data."""
    channel_names = case.channel_names or []
    by_name = {name: i for i, name in enumerate(channel_names)}
    windows = protocol_windows([s.model_dump() for s in case.spans])
    if case.channel_names is None or case.condition_map is None or case.reference is None:
        return "insufficient_metadata"
    if not set(SEMANTIC_LABELS) <= set(case.condition_map.values()):
        return "insufficient_metadata"

    roi_names, roi_min = _ROI_PROFILES[plan.roi_profile]
    flagged = set(case.bad_channels) if plan.apply_supplied_flags else set()
    eligible = []
    for name in roi_names:
        if name not in by_name or name in flagged:
            continue
        row = signal[by_name[name]]
        finite = row[np.isfinite(row)]
        if finite.size < 2:
            continue
        if (finite.max() - finite.min()) / UV < _PP_LOW_UV:
            continue
        eligible.append(name)
    if len(eligible) < roi_min:
        return "insufficient_roi_channels"

    roi_idx = [by_name[n] for n in eligible]
    bad_spans = [(s.start, s.end) for s in case.bad_spans] if plan.apply_supplied_flags else []
    label_windows: dict[str, list[tuple[int, int]]] = {label: [] for label in SEMANTIC_LABELS}
    for code, ws in windows.items():
        label = case.condition_map[code]
        if label in label_windows:
            label_windows[label].extend(ws)
    outcomes = {}
    for label in SEMANTIC_LABELS:
        candidates = label_windows.get(label, [])
        accepted = [
            (s, e)
            for s, e in candidates
            if _window_valid(signal, roi_idx, s, e) and not any(s < be and e > bs for bs, be in bad_spans)
        ]
        outcomes[label] = (len(candidates), accepted)
        if not candidates or len(accepted) / len(candidates) < 0.5 or len(accepted) < plan.minimum_count:
            return "insufficient_clean_windows"
    powers = {label: _alpha_power_uv2(signal, roi_idx, accepted) for label, (_, accepted) in outcomes.items()}
    if any(power < _POWER_FLOOR_UV2 for power in powers.values()):
        return "unresolvable_band_power"
    return "answerable"


def _window_valid_planned(signal: np.ndarray, roi_idx: list[int], start: int, end: int) -> bool:
    for ch in roi_idx:
        segment = signal[ch, start:end]
        if not np.isfinite(segment).all():
            return False
        pp = (segment.max() - segment.min()) / UV
        if pp < _PP_LOW_UV or pp > _PP_PLANNED_HIGH_UV:
            return False
    return True


def generate_case(spec: CaseSpec, output_root: Path) -> CaseBundle:
    """Generate one task's public case, verifier spec and provenance under output_root."""
    if spec.family == "erp_mean_contrast":
        return _generate_erp_case(spec, output_root)
    recipe = SpectralRecipe.from_parameters(spec.parameters)
    spec_sha = hashlib.sha256(spec.model_dump_json().encode()).hexdigest()

    for attempt in range(_MAX_ATTEMPTS):
        streams = signals.build_streams(spec.seed, spec.family, attempt)
        channel_names, channel_types = signals.build_montage(recipe, streams["montage"])
        spans, windows_by_label, total, decoys = signals.build_layout(recipe, streams["layout"])
        signal, latents = signals.build_signal(recipe, channel_names, spans, windows_by_label, decoys, total, streams)
        applied = signals.apply_defects(recipe, signal, channel_names, spans, windows_by_label, decoys, streams)
        try:
            verify_synthesis(
                signal,
                channel_names,
                windows_by_label,
                {(w["start"], w["end"]) for w in applied["defects"]["windows"]},
                {d["channel"]: d["kind"] for d in applied["defects"]["channels"]},
                applied["supplied"],
                recipe.variant,
            )
        except SynthesisMismatch:
            continue
        case = _build_public_case(spec, recipe, channel_names, channel_types, spans, applied, signal)
        outcome = resolve_intended_outcome(signal, case, spec.plan)
        break
    else:
        raise RuntimeError(
            f"could not synthesize a self-consistent recording for seed {spec.seed} "
            f"variant {recipe.variant} after {_MAX_ATTEMPTS} attempts"
        )
    return _write_bundle(
        spec, output_root, spec_sha, GENERATOR_VERSION, recipe, latents, applied, attempt, outcome, case, signal
    )


def _write_bundle(
    spec: CaseSpec,
    output_root: Path,
    spec_sha: str,
    generator_version: str,
    recipe,
    latents: dict,
    applied: dict,
    attempt: int,
    outcome: str,
    case: PublicCase,
    signal: np.ndarray,
) -> CaseBundle:
    public_dir = output_root / "public" / spec.task_id
    public_dir.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    np.save(buffer, signal, allow_pickle=False)
    signal_bytes = buffer.getvalue()
    digest = hashlib.sha256(signal_bytes).hexdigest()
    (public_dir / "signal.npy").write_bytes(signal_bytes)
    case = case.model_copy(update={"input_digest": digest})
    (public_dir / "case.json").write_text(case.model_dump_json(indent=2) + "\n")

    verifier = VerifierSpec(
        task_id=spec.task_id,
        input_digest=digest,
        registry_version="eeg_v0",
        required_plan=spec.plan,
    )
    verifier_path = output_root / "trusted" / "verifier" / f"{spec.task_id}.json"
    verifier_path.parent.mkdir(parents=True, exist_ok=True)
    verifier_bytes = (verifier.model_dump_json(indent=2) + "\n").encode()
    verifier_path.write_bytes(verifier_bytes)

    provenance = {
        "generator_version": generator_version,
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "spec_sha256": spec_sha,
        "case_spec": json.loads(spec.model_dump_json()),
        "recipe": recipe.values,
        "latents": latents,
        "variant": recipe.variant,
        "goal_family": signals.GOAL_FAMILIES[recipe.get_int("goal_family")],
        "relabel": recipe.get_int("relabel"),
        "injected_defects": applied["defects"],
        "supplied_flags": applied["supplied"],
        "attempts": attempt + 1,
        "intended_outcome": outcome,
        "input_digest": digest,
        "signal_fingerprint": build_signal_fingerprint(signal),
        "verifier_sha256": hashlib.sha256(verifier_bytes).hexdigest(),
    }
    if recipe.values.get("pair_phrasing", 0.0) == 1.0:
        provenance["split_reason"] = "count_boundary"
    provenance_path = output_root / "private" / "provenance" / f"{spec.task_id}.json"
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")

    load_public_case(output_root / "public", spec.task_id)
    return CaseBundle(
        public_dir=str(public_dir),
        verifier_ref=str(verifier_path),
        provenance_ref=str(provenance_path),
        input_digest=digest,
    )


def _build_public_case(
    spec: CaseSpec,
    recipe: SpectralRecipe,
    channel_names: list[str],
    channel_types: list[str],
    spans: list[dict],
    applied: dict,
    signal: np.ndarray,
) -> PublicCase:
    kind = recipe.get_int("metadata_kind")
    public_map = signals.resolve_public_map(recipe)
    expected_map = {} if public_map is None else dict(public_map)
    if dict(spec.plan.condition_map) != expected_map:
        raise ValueError(
            f"plan.condition_map {dict(spec.plan.condition_map)} does not match the "
            f"recording's public map {expected_map}"
        )
    public_channels = None if kind == 4 else channel_names
    public_types = None if kind == 4 else channel_types
    reference = None if kind == 3 else signals.REFERENCES[recipe.get_int("reference_idx")]
    has_flags = bool(applied["supplied"]["bad_channels"] or applied["supplied"]["bad_spans"])
    goal = build_goal(spec, recipe, has_flags)
    return PublicCase(
        schema_version="eeg_v0",
        registry_version="eeg_v0",
        task_id=spec.task_id,
        family=spec.family,
        goal=goal,
        recording_handle=f"rec-{spec.task_id}",
        input_digest="0" * 64,
        shape=list(signal.shape),
        sampling_rate=250,
        units="V",
        channel_names=public_channels,
        channel_types=public_types,
        reference=reference,
        condition_map=public_map,
        bad_channels=list(applied["supplied"]["bad_channels"]),
        bad_spans=[Span(start=s["start"], end=s["end"]) for s in applied["supplied"]["bad_spans"]],
        spans=[{"start": s["start"], "end": s["end"], "code": s["code"]} for s in spans],
        events=[],
    )


def build_signal_fingerprint(signal: np.ndarray) -> str:
    """Scale/sign-invariant hash over a fixed decimated subset of each channel."""
    rows = []
    for row in signal:
        finite = row[np.isfinite(row)]
        if finite.size < 2:
            rows.append("dead")
            continue
        centered = finite - finite.mean()
        rms = np.sqrt(np.mean(centered**2)) or 1.0
        canonical = centered / rms
        if canonical[np.abs(canonical).argmax()] < 0:
            canonical = -canonical
        rows.append(np.round(canonical[::97], 4).tobytes())
    return hashlib.sha256(b"|".join(r if isinstance(r, bytes) else r.encode() for r in rows)).hexdigest()


def export_public_case(bundle: CaseBundle, destination: Path) -> PublicCase:
    """Copy only case.json and signal.npy into destination/TASK_ID and re-validate."""
    source = Path(bundle.public_dir)
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f"public_dir {source} is missing or a symlink")
    task_id = source.name
    target = destination / task_id
    if target.is_symlink():
        raise ValueError(f"destination {target} is a symlink")
    if target.exists():
        for name in ("case.json", "signal.npy"):
            existing, incoming = target / name, source / name
            if not existing.exists() or existing.is_symlink() or existing.read_bytes() != incoming.read_bytes():
                raise ValueError(f"destination {target} already holds differing content")
    else:
        target.mkdir(parents=True)
    for name in ("case.json", "signal.npy"):
        origin = source / name
        if origin.is_symlink():
            raise ValueError(f"refusing to export symlink {origin}")
        shutil.copyfile(origin, target / name)
    return load_public_case(destination, task_id)


_ERP_ROI_PROFILES = {
    name: (tuple(channels), minimum) for name, (channels, minimum) in PROTOCOLS["erp_mean_v0"]["roi_profiles"].items()
}
_ERP_PP_LOW_UV = 0.5
_ERP_PP_HIGH_UV = 150.0
_ERP_PP_PLANNED_HIGH_UV = 140.0


def _erp_epoch_pp_ok(signal: np.ndarray, roi_idx: list[int], s: int, high: float) -> bool:
    for ch in roi_idx:
        segment = signal[ch, s - erp.EPOCH_PRE : s + erp.EPOCH_POST]
        if not np.isfinite(segment).all():
            return False
        pp = (segment.max() - segment.min()) / UV
        if pp < _ERP_PP_LOW_UV or pp > high:
            return False
    return True


def _erp_epoch_rejected(signal: np.ndarray, roi_idx: list[int], s: int) -> bool:
    for ch in roi_idx:
        segment = signal[ch, s - erp.EPOCH_PRE : s + erp.EPOCH_POST]
        if not np.isfinite(segment).all():
            return True
        pp = (segment.max() - segment.min()) / UV
        if pp > _ERP_PP_HIGH_UV or pp < _ERP_PP_LOW_UV:
            return True
    return False


def verify_erp_synthesis(
    signal: np.ndarray,
    channel_names: list[str],
    events: list[dict],
    corrupt_ids: set[str],
    out_of_bounds: set[int],
    defect_channel_kinds: dict[str, str],
    supplied: dict,
    variant: str,
) -> None:
    """Plan-independent ERP self-check; raises SynthesisMismatch on any violation."""
    by_name = {name: i for i, name in enumerate(channel_names)}
    defect_channels = set(defect_channel_kinds)
    intact_idx = [by_name[n] for n in erp.ROI_CHANNELS if n in by_name and n not in defect_channels]
    n_samples = signal.shape[1]
    for i, event in enumerate(events):
        if event["label"] not in erp.SEMANTIC_LABELS:
            continue
        s = event["sample"]
        if i in out_of_bounds:
            if s - erp.EPOCH_PRE >= 0 and s + erp.EPOCH_POST <= n_samples:
                raise SynthesisMismatch(f"event {event['event_id']} intended incomplete but is in bounds")
        elif event["event_id"] in corrupt_ids:
            if intact_idx and not _erp_epoch_rejected(signal, intact_idx, s):
                raise SynthesisMismatch(f"planned-corrupt epoch of {event['event_id']} is clean")
        elif intact_idx and not _erp_epoch_pp_ok(signal, intact_idx, s, _ERP_PP_PLANNED_HIGH_UV):
            raise SynthesisMismatch(f"planned-clean epoch of {event['event_id']} violates QC")
    for name, kind in defect_channel_kinds.items():
        if name not in by_name:
            continue
        finite = signal[by_name[name]][np.isfinite(signal[by_name[name]])]
        if kind == "global_flat" and (not finite.size or (finite.max() - finite.min()) / UV >= _ERP_PP_LOW_UV):
            raise SynthesisMismatch(f"channel {name} intended flat but is not")
        if kind == "all_nonfinite" and finite.size >= 2:
            raise SynthesisMismatch(f"channel {name} intended dead but has finite samples")
    if variant != "matched_mean":
        for contrast_uv in _erp_combo_contrasts(signal, by_name, events, defect_channels, supplied, n_samples):
            if abs(abs(contrast_uv) - 0.1) < 0.01:
                raise SynthesisMismatch(f"measured ERP contrast {contrast_uv:.4f} uV too near the ±0.1 boundary")


def _erp_accepted_events(
    signal: np.ndarray,
    roi_idx: list[int],
    events: list[dict],
    label: str,
    bad_spans: list[tuple[int, int]],
    n_samples: int,
) -> list[int]:
    accepted = []
    for event in events:
        if event["label"] != label:
            continue
        s = event["sample"]
        if s - erp.EPOCH_PRE < 0 or s + erp.EPOCH_POST > n_samples:
            continue
        if not _erp_epoch_pp_ok(signal, roi_idx, s, _ERP_PP_HIGH_UV):
            continue
        if any(s - erp.EPOCH_PRE < be and s + erp.EPOCH_POST > bs for bs, be in bad_spans):
            continue
        accepted.append(s)
    return accepted


def _erp_baseline_mean_uv(signal: np.ndarray, roi_idx: list[int], samples: list[int]) -> float:
    values = []
    for s in samples:
        base = signal[roi_idx, s - erp.EPOCH_PRE : s].mean(axis=1)
        meas = signal[roi_idx, s + erp.MEAS_OFFSETS[0] : s + erp.MEAS_OFFSETS[1]].mean(axis=1)
        values.append(float(np.mean(meas - base)))
    return float(np.mean(values) / UV) if values else 0.0


def _erp_combo_contrasts(
    signal: np.ndarray,
    by_name: dict[str, int],
    events: list[dict],
    defect_channels: set[str],
    supplied: dict,
    n_samples: int,
) -> list[float]:
    """Measured baseline-corrected mean contrast (µV) for every plan combo."""
    out = []
    for roi_names, roi_min in _ERP_ROI_PROFILES.values():
        for apply_flags in (True, False):
            flagged = set(supplied["bad_channels"]) if apply_flags else set()
            eligible = []
            for name in roi_names:
                if name not in by_name or name in flagged or name in defect_channels:
                    continue
                row = signal[by_name[name]]
                finite = row[np.isfinite(row)]
                if finite.size < 2 or (finite.max() - finite.min()) / UV < _ERP_PP_LOW_UV:
                    continue
                eligible.append(by_name[name])
            if len(eligible) < roi_min:
                continue
            bad_spans = [(s["start"], s["end"]) for s in supplied["bad_spans"]] if apply_flags else []
            means = {}
            for label in erp.SEMANTIC_LABELS:
                accepted = _erp_accepted_events(signal, eligible, events, label, bad_spans, n_samples)
                if not accepted:
                    means = {}
                    break
                means[label] = _erp_baseline_mean_uv(signal, eligible, accepted)
            if len(means) != 2:
                continue
            first, second = erp.SEMANTIC_LABELS
            contrast = means[first] - means[second]
            out += [contrast, -contrast]
    return out


def resolve_erp_outcome(signal: np.ndarray, case: PublicCase, plan: AnalysisPlan) -> str:
    """Generator intent for an erp_mean_v0 plan; never raises on data."""
    if case.channel_names is None or case.condition_map is None or case.reference is None:
        return "insufficient_metadata"
    counts = {label: 0 for label in erp.SEMANTIC_LABELS}
    for label in case.condition_map.values():
        if label in counts:
            counts[label] += 1
    if any(count != 1 for count in counts.values()):
        return "insufficient_metadata"

    channel_names = case.channel_names or []
    by_name = {name: i for i, name in enumerate(channel_names)}
    roi_names, roi_min = _ERP_ROI_PROFILES[plan.roi_profile]
    flagged = set(case.bad_channels) if plan.apply_supplied_flags else set()
    eligible = []
    for name in roi_names:
        if name not in by_name or name in flagged:
            continue
        row = signal[by_name[name]]
        finite = row[np.isfinite(row)]
        if finite.size < 2:
            continue
        if (finite.max() - finite.min()) / UV < _ERP_PP_LOW_UV:
            continue
        eligible.append(name)
    if len(eligible) < roi_min:
        return "insufficient_roi_channels"

    roi_idx = [by_name[n] for n in eligible]
    code_by_label = {label: code for code, label in case.condition_map.items() if label in erp.SEMANTIC_LABELS}
    bad_spans = [(s.start, s.end) for s in case.bad_spans] if plan.apply_supplied_flags else []
    n_samples = signal.shape[1]
    for label in erp.SEMANTIC_LABELS:
        events = [{"label": label, "sample": e.sample} for e in case.events if e.code == code_by_label[label]]
        accepted = _erp_accepted_events(signal, roi_idx, events, label, bad_spans, n_samples)
        if not events or len(accepted) / len(events) < 0.5 or len(accepted) < plan.minimum_count:
            return "insufficient_clean_trials"
    return "answerable"


def _build_erp_public_case(
    spec: CaseSpec,
    recipe: "erp.ErpRecipe",
    channel_names: list[str],
    channel_types: list[str],
    events: list[dict],
    applied: dict,
    signal: np.ndarray,
) -> PublicCase:
    kind = recipe.get_int("metadata_kind")
    public_map = erp.resolve_public_map(recipe)
    expected_map = {} if public_map is None else dict(public_map)
    if dict(spec.plan.condition_map) != expected_map:
        raise ValueError(
            f"plan.condition_map {dict(spec.plan.condition_map)} does not match the "
            f"recording's public map {expected_map}"
        )
    public_channels = None if kind == 4 else channel_names
    public_types = None if kind == 4 else channel_types
    reference = None if kind == 3 else signals.REFERENCES[recipe.get_int("reference_idx")]
    public_events = [
        Event(event_id=e["event_id"], sample=e["sample"], code=e["code"])
        for e in sorted(events, key=lambda ev: ev["sample"])
    ]
    has_flags = bool(applied["supplied"]["bad_channels"] or applied["supplied"]["bad_spans"])
    goal = build_goal(spec, recipe, has_flags)
    return PublicCase(
        schema_version="eeg_v0",
        registry_version="eeg_v0",
        task_id=spec.task_id,
        family=spec.family,
        goal=goal,
        recording_handle=f"rec-{spec.task_id}",
        input_digest="0" * 64,
        shape=list(signal.shape),
        sampling_rate=250,
        units="V",
        channel_names=public_channels,
        channel_types=public_types,
        reference=reference,
        condition_map=public_map,
        bad_channels=list(applied["supplied"]["bad_channels"]),
        bad_spans=[Span(start=s["start"], end=s["end"]) for s in applied["supplied"]["bad_spans"]],
        spans=[],
        events=public_events,
    )


def _generate_erp_case(spec: CaseSpec, output_root: Path) -> CaseBundle:
    recipe = erp.ErpRecipe.from_parameters(spec.parameters)
    spec_sha = hashlib.sha256(spec.model_dump_json().encode()).hexdigest()

    for attempt in range(_MAX_ATTEMPTS):
        streams = signals.build_streams(spec.seed, spec.family, attempt)
        channel_names, channel_types = erp.build_montage(recipe, streams["montage"])
        events, total, decoys, out_of_bounds = erp.build_events(recipe, streams["layout"])
        signal, latents = erp.build_signal(recipe, channel_names, events, decoys, total, streams)
        applied = erp.apply_defects(recipe, signal, channel_names, events, decoys, streams)
        try:
            verify_erp_synthesis(
                signal,
                channel_names,
                events,
                {w["event_id"] for w in applied["defects"]["windows"]},
                out_of_bounds,
                {d["channel"]: d["kind"] for d in applied["defects"]["channels"]},
                applied["supplied"],
                recipe.variant,
            )
        except SynthesisMismatch:
            continue
        case = _build_erp_public_case(spec, recipe, channel_names, channel_types, events, applied, signal)
        outcome = resolve_erp_outcome(signal, case, spec.plan)
        break
    else:
        raise RuntimeError(
            f"could not synthesize a self-consistent ERP recording for seed {spec.seed} "
            f"variant {recipe.variant} after {_MAX_ATTEMPTS} attempts"
        )
    return _write_bundle(
        spec,
        output_root,
        spec_sha,
        erp.GENERATOR_VERSION,
        recipe,
        latents,
        applied,
        attempt,
        outcome,
        case,
        signal,
    )
