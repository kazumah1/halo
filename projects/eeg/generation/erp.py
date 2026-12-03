"""Deterministic synthetic oddball ERP synthesis for the erp_mean_contrast family.

Same determinism model as signals.py: recording bytes depend only on
(seed, family, parameters); every sampled choice lives in ErpRecipe.
"""

import numpy as np
from pydantic import BaseModel, ConfigDict

from projects.eeg.generation import signals
from projects.eeg.generation.signals import (
    GOAL_FAMILIES,
    MONTAGE,
    REFERENCES,
    SAMPLING_RATE,
    UV,
)

GENERATOR_VERSION = "erp_gen_v1"

VARIANTS = (
    "clean",
    "artifact_trials",
    "flat_channel",
    "dead_channel",
    "supplied_flags",
    "missing_roi_channel",
    "incomplete_epochs",
    "insufficient_trials",
    "insufficient_metadata",
    "matched_mean",
)
SEMANTIC_LABELS = ("target", "standard")
DISTRACTOR_LABELS = ("novel", "response")
ROI_CHANNELS = ("CPz", "Pz", "POz")
EVENT_VOCABS = (
    ("S 1", "S 2", "S 3"),
    ("11", "12", "13"),
    ("stim_a", "stim_b", "stim_c"),
    ("A1", "B2", "C3"),
)
MATCHED_DELTAS_UV = (0.0, 0.05, -0.05, 0.09, -0.09, 0.11, -0.11, 0.5, -0.5)
EPOCH_PRE = 50
EPOCH_POST = 200
EPOCH_SAMPLES = EPOCH_PRE + EPOCH_POST
MEAS_OFFSETS = (75, 125)
MIN_EVENT_GAP = EPOCH_SAMPLES

ERP_RECIPE_FIELDS = {
    "variant": (0, len(VARIANTS) - 1, True),
    "n_channels": (10, 20, True),
    "eog": (0, 1, True),
    "reference_idx": (0, len(REFERENCES) - 1, True),
    "vocab_idx": (0, len(EVENT_VOCABS) - 1, True),
    "code_swap": (0, 1, True),
    "n_trials": (70, 140, True),
    "target_frac_x100": (25, 50, True),
    "lead_in": (300, 3000, True),
    "tail": (0, 2000, True),
    "noise_beta": (0.8, 1.6, False),
    "sensor_uv": (3.0, 10.0, False),
    "line_hz": (50.0, 60.0, True),
    "line_uv": (0.0, 2.0, False),
    "drift_uv": (0.0, 3.0, False),
    "alpha_peak_hz": (8.5, 12.0, False),
    "alpha_uv": (0.0, 3.0, False),
    "n1_uv": (2.0, 6.0, False),
    "p2_uv": (1.0, 4.0, False),
    "late_uv": (3.0, 10.0, False),
    "late_diff_uv": (-4.0, 8.0, False),
    "metadata_kind": (0, 4, True),
    "missing_n": (1, 2, True),
    "corrupt_n": (0, 200, True),
    "flag_spans_n": (1, 3, True),
    "matched_delta_idx": (0, len(MATCHED_DELTAS_UV) - 1, True),
    "incomplete_n": (1, 3, True),
    "distractor": (0, 1, True),
    "distractor_label_idx": (0, len(DISTRACTOR_LABELS) - 1, True),
    "distractor_frac_x100": (5, 30, True),
    "relabel": (0, 1, True),
    "goal_family": (0, len(GOAL_FAMILIES) - 1, True),
}


class ErpRecipe(BaseModel):
    """Fully replayable sampling choices for one erp_mean_contrast recording."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    values: dict[str, float]

    @classmethod
    def from_parameters(cls, parameters: dict[str, float]) -> "ErpRecipe":
        if set(parameters) != set(ERP_RECIPE_FIELDS):
            raise ValueError(
                f"erp recipe keys differ from the field set: "
                f"missing {sorted(set(ERP_RECIPE_FIELDS) - set(parameters))}, "
                f"extra {sorted(set(parameters) - set(ERP_RECIPE_FIELDS))}"
            )
        for name, (lo, hi, integral) in ERP_RECIPE_FIELDS.items():
            value = parameters[name]
            if not lo <= value <= hi or (integral and value != int(value)):
                raise ValueError(f"erp recipe field {name}={value} outside [{lo}, {hi}] or non-integral")
        return cls(values=dict(parameters))

    def to_parameters(self) -> dict[str, float]:
        return dict(self.values)

    def get(self, name: str) -> float:
        return self.values[name]

    def get_int(self, name: str) -> int:
        return int(self.values[name])

    @property
    def variant(self) -> str:
        return VARIANTS[self.get_int("variant")]


def sample_erp_recipe(rng: np.random.Generator, variant: str) -> ErpRecipe:
    """Sample realistic recipe values for the given ERP variant name."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown erp variant {variant!r}; expected one of {VARIANTS}")
    pick = {
        "variant": VARIANTS.index(variant),
        "n_channels": rng.integers(10, 21),
        "eog": rng.integers(0, 2),
        "reference_idx": rng.integers(0, len(REFERENCES)),
        "vocab_idx": rng.integers(0, len(EVENT_VOCABS)),
        "code_swap": rng.integers(0, 2),
        "n_trials": rng.integers(70, 141),
        "target_frac_x100": rng.integers(25, 51),
        "lead_in": rng.integers(300, 3001),
        "tail": rng.integers(0, 2001),
        "noise_beta": rng.uniform(0.8, 1.6),
        "sensor_uv": rng.uniform(3.0, 10.0),
        "line_hz": rng.choice([50.0, 60.0]),
        "line_uv": rng.uniform(0.0, 2.0),
        "drift_uv": rng.uniform(0.0, 3.0),
        "alpha_peak_hz": rng.uniform(8.5, 12.0),
        "alpha_uv": rng.uniform(0.0, 3.0),
        "n1_uv": rng.uniform(2.0, 6.0),
        "p2_uv": rng.uniform(1.0, 4.0),
        "late_uv": rng.uniform(3.0, 10.0),
        "late_diff_uv": _sample_late_diff(rng),
        "metadata_kind": rng.integers(1, 5) if variant == "insufficient_metadata" else 0,
        "missing_n": rng.integers(1, 3),
        "corrupt_n": 0,
        "flag_spans_n": rng.integers(1, 4),
        "matched_delta_idx": rng.integers(0, len(MATCHED_DELTAS_UV)),
        "incomplete_n": rng.integers(1, 4) if variant == "incomplete_epochs" else 1,
        "distractor": 0,
        "distractor_label_idx": rng.integers(0, len(DISTRACTOR_LABELS)),
        "distractor_frac_x100": rng.integers(5, 31),
        "relabel": 0,
        "goal_family": 0,
    }
    if variant == "artifact_trials":
        pick["corrupt_n"] = rng.integers(2, 8)
    elif variant == "insufficient_trials":
        # Reject >60% of all trials so retention fails under any minimum_count.
        pick["corrupt_n"] = int(0.62 * pick["n_trials"]) + rng.integers(0, 4)
    return ErpRecipe(values={k: float(v) for k, v in pick.items()})


def _sample_late_diff(rng: np.random.Generator) -> float:
    """Latent target-minus-standard late amplitude in µV."""
    draw = rng.uniform()
    if draw < 0.70:
        return float(rng.uniform(2.0, 8.0))
    if draw < 0.90:
        return float(rng.uniform(-4.0, -1.0))
    return float(rng.uniform(-0.049, 0.049))


def resolve_condition_codes(recipe: ErpRecipe) -> dict[str, str]:
    """Public condition_map {code: label} implied by the recipe.

    `relabel` swaps which code carries target vs standard; a `distractor`
    adds a third code mapped to novel/response. Neither touches signal bytes.
    """
    code_a, code_b, code_d = EVENT_VOCABS[recipe.get_int("vocab_idx")]
    first, second = SEMANTIC_LABELS if not recipe.get_int("code_swap") else SEMANTIC_LABELS[::-1]
    if recipe.get_int("relabel"):
        first, second = second, first
    mapping = {code_a: first, code_b: second}
    if recipe.get_int("distractor"):
        mapping[code_d] = DISTRACTOR_LABELS[recipe.get_int("distractor_label_idx")]
    return mapping


def resolve_public_map(recipe: ErpRecipe) -> dict[str, str] | None:
    """The public condition_map a recipe emits, honoring insufficient_metadata kinds."""
    codes = resolve_condition_codes(recipe)
    kind = recipe.get_int("metadata_kind")
    if kind == 1:
        return None
    if kind == 2:
        return {code: "target" for code in codes}
    return codes


def build_montage(recipe: ErpRecipe, rng: np.random.Generator) -> tuple[list[str], list[str]]:
    """Random channel subset/order; CPz/Pz/POz present unless the variant drops them."""
    roi = list(ROI_CHANNELS)
    if recipe.variant == "missing_roi_channel":
        drop = rng.choice(roi, size=recipe.get_int("missing_n"), replace=False)
        roi = [name for name in roi if name not in set(drop)]
    others = [name for name in MONTAGE if name not in ROI_CHANNELS]
    n_others = min(recipe.get_int("n_channels") - len(roi), len(others))
    chosen = list(rng.choice(others, size=n_others, replace=False))
    names = roi + chosen
    rng.shuffle(names)
    types = ["eeg"] * len(names)
    if recipe.get_int("eog"):
        names.append("EOG")
        types.append("eog")
    return names, types


def build_events(recipe: ErpRecipe, rng: np.random.Generator) -> tuple[list[dict], int, set[int], set[int]]:
    """Lay out jittered events; returns (events, total_samples, decoys, out_of_bounds).

    Each event is {"sample", "code", "label"}; decoys are matched_mean trials
    destined for corruption; out_of_bounds marks deliberately incomplete
    epochs (incomplete_epochs variant).
    """
    n_trials = recipe.get_int("n_trials")
    if recipe.variant == "matched_mean":
        n_trials += n_trials % 2  # equal banks per condition
    n_target = int(round(n_trials * recipe.get_int("target_frac_x100") / 100.0))
    if recipe.variant == "matched_mean":
        n_target = n_trials // 2
    labels: list[tuple[str, bool]] = [(SEMANTIC_LABELS[0], False)] * n_target + [(SEMANTIC_LABELS[1], False)] * (
        n_trials - n_target
    )
    if recipe.variant == "matched_mean":
        # Extra corrupted epochs on top of the balanced banks so candidate
        # counts differ while accepted banks stay exactly permuted.
        decoy_label = SEMANTIC_LABELS[int(rng.integers(0, 2))]
        labels += [(decoy_label, True)] * int(rng.integers(1, 4))
    if recipe.get_int("distractor"):
        distractor_label = DISTRACTOR_LABELS[recipe.get_int("distractor_label_idx")]
        n_dist = max(1, int(n_trials * recipe.get_int("distractor_frac_x100") / 100.0))
        labels += [(distractor_label, False)] * n_dist
    rng.shuffle(labels)
    code_by_label = {label: code for code, label in resolve_condition_codes(recipe).items()}
    events: list[dict] = []
    cursor = recipe.get_int("lead_in")
    for label, is_decoy in labels:
        events.append(
            {"sample": cursor, "code": code_by_label[label], "label": label, "decoy": is_decoy, "oob": False}
        )
        cursor += int(rng.integers(280, 421))
    total = cursor + recipe.get_int("tail")
    if recipe.variant == "incomplete_epochs":
        n_incomplete = min(recipe.get_int("incomplete_n"), len(events))
        n_front = 1 + int(rng.integers(0, n_incomplete))
        front_slots = rng.permutation(range(0, EPOCH_PRE))
        back_slots = rng.permutation(range(max(0, total - EPOCH_POST + 1), total))
        picks = rng.choice(len(events), size=n_incomplete, replace=False)
        for i, idx in enumerate(sorted(int(p) for p in picks)):
            if i < n_front:
                events[int(idx)]["sample"] = int(front_slots[i])
            else:
                events[int(idx)]["sample"] = int(back_slots[i - n_front])
            events[int(idx)]["oob"] = True

    events.sort(key=lambda e: e["sample"])
    decoys = {i for i, e in enumerate(events) if e.pop("decoy")}
    out_of_bounds = {i for i, e in enumerate(events) if e.pop("oob")}
    for i, e in enumerate(events):
        e["event_id"] = f"e{i:04d}"
    return events, total, decoys, out_of_bounds


def _erp_weights(channel_names: list[str]) -> np.ndarray:
    """Centroparietal topography: strong near Pz/CPz, weak frontally."""
    positions = np.array([MONTAGE.get(name, (0.0, 1.2)) for name in channel_names])
    anchor = np.array([0.0, -0.55])
    return np.exp(-np.sum((positions - anchor) ** 2, axis=1) / (2 * 0.4**2))


def _bump(t: np.ndarray, center: float, width: float, amp: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((t - center) / width) ** 2)


def build_signal(
    recipe: ErpRecipe,
    channel_names: list[str],
    events: list[dict],
    decoys: set[int],
    total: int,
    streams: dict[str, np.random.Generator],
) -> tuple[np.ndarray, dict]:
    """Synthesize the [channel, sample] float64 array and latent bookkeeping."""
    rng_bg, rng_alpha = streams["background"], streams["alpha"]
    n_ch = len(channel_names)
    signal = np.zeros((n_ch, total))
    positions = np.array([MONTAGE.get(name, (0.0, 1.2)) for name in channel_names])
    alpha_weights = np.exp(-np.sum((positions - np.array([0.0, -1.0])) ** 2, axis=1) / (2 * 0.45**2))
    n_sources = 4
    source_pos = rng_bg.uniform(-1.0, 1.0, size=(n_sources, 2))
    mixing = np.exp(-np.sum((positions[:, None, :] - source_pos[None]) ** 2, axis=2) / (2 * 0.7**2))
    mixing /= mixing.sum(axis=1, keepdims=True) + 1e-12
    for src in range(n_sources):
        signal += mixing[:, src : src + 1] * signals.colored_noise(rng_bg, total, recipe.get("noise_beta"))
    signal *= recipe.get("sensor_uv") * UV
    signal += rng_bg.standard_normal((n_ch, total)) * (0.4 * recipe.get("sensor_uv") * UV)
    t_sec = np.arange(total) / SAMPLING_RATE
    signal += (recipe.get("line_uv") * UV) * np.sin(
        2 * np.pi * recipe.get("line_hz") * t_sec + rng_bg.uniform(0, 2 * np.pi, size=(n_ch, 1))
    )
    signal += (recipe.get("drift_uv") * UV) * signals.colored_noise(rng_bg, total, 2.2)
    signal += (
        signals.alpha_source(rng_alpha, total, recipe.get("alpha_peak_hz"))
        * (recipe.get("alpha_uv") * UV)
        * alpha_weights[:, None]
    )

    erp_weights = _erp_weights(channel_names)
    rng_trial = streams["layout"]
    if recipe.variant == "matched_mean":
        _add_matched_epochs(recipe, signal, channel_names, events, decoys, erp_weights, streams)
    else:
        for event in events:
            _add_trial(recipe, signal, event["sample"], event["label"], erp_weights, rng_trial)
    latents = {
        "late_diff_uv": recipe.get("late_diff_uv"),
        "n1_uv": recipe.get("n1_uv"),
        "p2_uv": recipe.get("p2_uv"),
        "late_uv": recipe.get("late_uv"),
        "sensor_uv": recipe.get("sensor_uv"),
        "noise_beta": recipe.get("noise_beta"),
        "line_hz": recipe.get("line_hz"),
        "matched_delta_uv": MATCHED_DELTAS_UV[recipe.get_int("matched_delta_idx")],
    }
    return signal, latents


def _add_trial(
    recipe: ErpRecipe,
    signal: np.ndarray,
    s: int,
    label: str,
    weights: np.ndarray,
    rng: np.random.Generator,
) -> None:
    """One trial's components: N1/P2 plus condition-specific late positivity."""
    start = max(0, s - EPOCH_PRE)
    end = min(signal.shape[1], s + EPOCH_POST + 20)
    if end <= start:
        return
    t = np.arange(start, end) - s
    amp_jitter = 1.0 + rng.uniform(-0.3, 0.3)
    shift = rng.uniform(-5.0, 5.0)  # ±20 ms latency jitter
    wave = (
        _bump(t, 25.0 + shift, 10.0, -recipe.get("n1_uv"))
        + _bump(t, 50.0 + shift, 12.0, recipe.get("p2_uv"))
        + _bump(t, 75.0 + rng.uniform(0, 37.0) + shift, 25.0, recipe.get("late_uv"))
    )
    if label == "target":
        wave += _bump(t, 75.0 + rng.uniform(0, 37.0) + shift, 25.0, recipe.get("late_diff_uv"))
    signal[:, start:end] += (wave * amp_jitter) * UV * weights[:, None]


def _matched_bump(delta_uv: float) -> np.ndarray:
    """Smooth 250-sample bump: mean 0 over baseline [0,50), mean delta over [125,175)."""
    t = np.arange(EPOCH_SAMPLES)
    raw = np.exp(-0.5 * ((t - 150.0) / 25.0) ** 2)
    shifted = raw - raw[:EPOCH_PRE].mean()
    scale = shifted[MEAS_OFFSETS[0] + EPOCH_PRE : MEAS_OFFSETS[1] + EPOCH_PRE].mean()
    if abs(scale) < 1e-12:
        raise ValueError("matched bump has no measurement-window response")
    return shifted * (delta_uv / scale)


def _add_matched_epochs(
    recipe: ErpRecipe,
    signal: np.ndarray,
    channel_names: list[str],
    events: list[dict],
    decoys: set[int],
    weights: np.ndarray,
    streams: dict[str, np.random.Generator],
) -> None:
    """Exact-ratio construction: standard epochs are permuted target epochs + delta bump."""
    rng = streams["windows"]
    first, second = SEMANTIC_LABELS
    bank_events = {
        label: [e for i, e in enumerate(events) if e["label"] == label and i not in decoys]
        for label in SEMANTIC_LABELS
    }
    n_win = len(bank_events[first])
    if len(bank_events[second]) != n_win:
        raise ValueError("matched_mean requires equal epoch counts per condition")
    n_ch = len(channel_names)
    bank = np.zeros((n_ch, n_win, EPOCH_SAMPLES))
    for ch in range(n_ch):
        for k in range(n_win):
            background = signals.colored_noise(rng, EPOCH_SAMPLES, recipe.get("noise_beta"))
            alpha = signals.alpha_block(rng, EPOCH_SAMPLES, recipe.get("alpha_peak_hz"), recipe.get("alpha_uv"))
            t = np.arange(EPOCH_SAMPLES) - EPOCH_PRE
            wave = (
                _bump(t, 25.0, 10.0, -recipe.get("n1_uv"))
                + _bump(t, 50.0, 12.0, recipe.get("p2_uv"))
                + _bump(t, 95.0, 25.0, recipe.get("late_uv"))
            )
            bank[ch, k] = (background * recipe.get("sensor_uv") + alpha * weights[ch] + wave * weights[ch]) * UV
    permutation = rng.permutation(n_win)
    delta = MATCHED_DELTAS_UV[recipe.get_int("matched_delta_idx")]
    bump = _matched_bump(delta) * UV
    roi_mask = np.array([name in ROI_CHANNELS for name in channel_names])
    for k, event in enumerate(bank_events[first]):
        s = event["sample"]
        signal[:, s - EPOCH_PRE : s + EPOCH_POST] = bank[:, k, :]
    for k, event in enumerate(bank_events[second]):
        s = event["sample"]
        signal[:, s - EPOCH_PRE : s + EPOCH_POST] = bank[:, permutation[k], :]
        signal[np.ix_(np.where(roi_mask)[0], np.arange(s - EPOCH_PRE, s + EPOCH_POST))] -= bump[:, None].T
    for i, event in enumerate(events):
        if event["label"] not in SEMANTIC_LABELS or i in decoys:
            s = event["sample"]
            lo, hi = max(0, s - EPOCH_PRE), min(signal.shape[1], s + EPOCH_POST)
            signal[:, lo:hi] += rng.standard_normal((n_ch, hi - lo)) * recipe.get("sensor_uv") * UV


def apply_defects(
    recipe: ErpRecipe,
    signal: np.ndarray,
    channel_names: list[str],
    events: list[dict],
    decoys: set[int],
    streams: dict[str, np.random.Generator],
) -> dict:
    """Inject ROI defects for the active variant; returns defect and supplied-flag records."""
    rng = streams["defects"]
    roi_idx = [i for i, name in enumerate(channel_names) if name in ROI_CHANNELS]
    defects: dict = {"channels": [], "windows": [], "kind": recipe.variant}
    supplied: dict = {"bad_channels": [], "bad_spans": []}
    variant = recipe.variant

    def epoch_range(event: dict) -> tuple[int, int]:
        return event["sample"] - EPOCH_PRE, event["sample"] + EPOCH_POST

    for idx in sorted(decoys):
        start, end = epoch_range(events[idx])
        signals.corrupt_window(signal, roi_idx, start, end, "pop", rng)
        defects["windows"].append(
            {
                "label": events[idx]["label"],
                "event_id": events[idx]["event_id"],
                "start": start,
                "end": end,
                "kind": "pop",
            }
        )
    candidate_idx = [i for i, e in enumerate(events) if e["label"] in SEMANTIC_LABELS]
    if variant == "flat_channel":
        ch = int(rng.choice(roi_idx))
        signal[ch] = rng.uniform(-5, 5) * UV + rng.standard_normal(signal.shape[1]) * 0.03 * UV
        defects["channels"].append({"channel": channel_names[ch], "kind": "global_flat"})
    elif variant == "dead_channel":
        ch = int(rng.choice(roi_idx))
        signal[ch] = np.nan
        defects["channels"].append({"channel": channel_names[ch], "kind": "all_nonfinite"})
    elif variant in ("artifact_trials", "insufficient_trials"):
        n_corrupt = min(recipe.get_int("corrupt_n"), len(candidate_idx))
        chosen = rng.choice(len(candidate_idx), size=n_corrupt, replace=False)
        for i in chosen:
            idx = candidate_idx[int(i)]
            start, end = epoch_range(events[idx])
            kind = str(rng.choice(["pop", "nan", "flatline"]))
            signals.corrupt_window(signal, roi_idx, start, end, kind, rng)
            defects["windows"].append(
                {
                    "label": events[idx]["label"],
                    "event_id": events[idx]["event_id"],
                    "start": start,
                    "end": end,
                    "kind": kind,
                }
            )
    elif variant == "supplied_flags":
        ch = int(rng.choice(roi_idx))
        signal[ch] += rng.standard_normal(signal.shape[1]) * 12.0 * UV
        supplied["bad_channels"] = [channel_names[ch]]
        picks = rng.choice(
            len(candidate_idx), size=min(recipe.get_int("flag_spans_n"), len(candidate_idx)), replace=False
        )
        epoch_ranges = sorted(epoch_range(events[i]) for i in candidate_idx)
        for i in picks:
            start, end = epoch_range(events[candidate_idx[int(i)]])
            supplied["bad_spans"].append({"start": start, "end": end, "intent": "whole_window"})
        touching_sites = []
        for start, _ in epoch_ranges:
            preceding_end = max((e for _, e in epoch_ranges if e <= start), default=0)
            if start > preceding_end:
                touching_sites.append((preceding_end, start))
        if touching_sites:
            region_end, window_start = touching_sites[int(rng.integers(0, len(touching_sites)))]
            length = int(min(window_start - region_end, rng.integers(50, 300)))
            supplied["bad_spans"].append({"start": window_start - length, "end": window_start, "intent": "touching"})
        if candidate_idx:
            start, end = epoch_range(events[candidate_idx[int(rng.integers(0, len(candidate_idx)))]])
            supplied["bad_spans"].append(
                {"start": start + 40, "end": min(end, start + 260), "intent": "partial_overlap"}
            )
    return {"defects": defects, "supplied": supplied}
