"""Deterministic synthetic 250 Hz EEG synthesis for the alpha_compare family.

Recording bytes depend only on (CaseSpec.seed, family, parameters): every
sampled choice lives in SpectralRecipe, and all draws come from named streams
of SeedSequence([seed, family]) so adding a component cannot shift others.
"""

import numpy as np
from pydantic import BaseModel, ConfigDict

GENERATOR_VERSION = "spectral_gen_v3"

FAMILY_IDS = {"alpha_compare": 1, "erp_mean_contrast": 2}

VARIANTS = (
    "clean",
    "artifact_windows",
    "flat_channel",
    "dead_channel",
    "supplied_flags",
    "missing_roi_channel",
    "insufficient_windows",
    "insufficient_metadata",
    "matched_power",
    "unresolvable_power",
)

WINDOW_SAMPLES = 500
SAMPLING_RATE = 250
UV = 1e-6

# Rough 2D scalp positions; ROI profiles resolve against these names.
MONTAGE = {
    "Fp1": (-0.30, 1.00),
    "Fp2": (0.30, 1.00),
    "F7": (-0.90, 0.70),
    "F8": (0.90, 0.70),
    "F3": (-0.50, 0.55),
    "F4": (0.50, 0.55),
    "Fz": (0.00, 0.60),
    "T7": (-1.00, 0.00),
    "T8": (1.00, 0.00),
    "C3": (-0.60, 0.10),
    "C4": (0.60, 0.10),
    "Cz": (0.00, 0.00),
    "CPz": (0.00, -0.40),
    "P3": (-0.50, -0.50),
    "P4": (0.50, -0.50),
    "Pz": (0.00, -0.60),
    "POz": (0.00, -0.85),
    "O1": (-0.35, -0.95),
    "O2": (0.35, -0.95),
    "Oz": (0.00, -1.00),
}
ROI_CHANNELS = ("O1", "O2", "P3", "P4")
FRONTAL_CHANNELS = ("Fp1", "Fp2", "F7", "F8")
TEMPORAL_CHANNELS = ("T7", "T8")

REFERENCES = ("linked_mastoids", "Cz", "average", "FCz")
# Deliberately non-semantic code triples: they must not reveal condition meaning.
CONDITION_VOCABS = (
    ("C1", "C2", "C3"),
    ("11", "12", "13"),
    ("S 1", "S 2", "S 3"),
    ("rest_a", "rest_b", "rest_x"),
    ("A1", "B2", "D4"),
)
DISTRACTOR_LABELS = ("photic_stimulation", "hyperventilation", "task")
SEMANTIC_LABELS = ("eyes_open", "eyes_closed")
GOAL_FAMILIES = (
    "direct",
    "question",
    "channel_explicit",
    "lab_request",
    "ratio_wording",
    "shorthand",
    "narrative",
    "minimum_seconds",
    "minimum_windows",
)
MATCHED_GAINS_DB = (0.0, 0.05, -0.05, 0.09, -0.09, 0.11, -0.11, 0.5, -0.5)

# (lower bound, upper bound, integral-valued) per recipe key.
RECIPE_FIELDS = {
    "variant": (0, len(VARIANTS) - 1, True),
    "n_channels": (10, 20, True),
    "eog": (0, 1, True),
    "reference_idx": (0, len(REFERENCES) - 1, True),
    "vocab_idx": (0, len(CONDITION_VOCABS) - 1, True),
    "code_swap": (0, 1, True),
    "blocks_open": (1, 3, True),
    "blocks_closed": (1, 3, True),
    "extra_open": (0, 6, True),
    "extra_closed": (0, 6, True),
    "noise_beta": (0.8, 1.6, False),
    "sensor_uv": (3.0, 10.0, False),
    "line_hz": (50.0, 60.0, True),
    "line_uv": (0.0, 2.0, False),
    "drift_uv": (0.0, 3.0, False),
    "alpha_peak_hz": (8.5, 12.0, False),
    "alpha_uv": (4.0, 12.0, False),
    "alpha_log_ratio_db": (-10.0, 13.0, False),
    "matched_gain_db": (-0.5, 0.5, False),
    "metadata_kind": (0, 4, True),
    "missing_n": (1, 2, True),
    "corrupt_n": (0, 40, True),
    "flag_spans_n": (1, 4, True),
    "sine_amp_uv": (2.0, 5.0, False),
    "sine_condition": (0, 1, True),
    "blink_n": (0, 8, True),
    "burst_n": (0, 6, True),
    "distractor": (0, 1, True),
    "distractor_label_idx": (0, len(DISTRACTOR_LABELS) - 1, True),
    "blocks_distractor": (1, 2, True),
    "distractor_amp_uv": (2.0, 12.0, False),
    "relabel": (0, 1, True),
    "goal_family": (0, len(GOAL_FAMILIES) - 1, True),
}


class SpectralRecipe(BaseModel):
    """Fully replayable sampling choices for one alpha_compare recording."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    values: dict[str, float]

    @classmethod
    def from_parameters(cls, parameters: dict[str, float]) -> "SpectralRecipe":
        """Rebuild a recipe from CaseSpec.parameters, rejecting unknown keys/ranges.

        `pair_phrasing` is an optional request-level key (0 or 1): absent or 0
        behaves exactly like a spec without it; 1 renders a parallel
        seconds-clause pair chosen by (seed, family) rather than plan hash.
        """
        optional = {"pair_phrasing"}
        required = set(parameters) - optional
        if required != set(RECIPE_FIELDS) or not set(parameters) <= set(RECIPE_FIELDS) | optional:
            raise ValueError(
                f"recipe keys differ from the v0 field set: "
                f"missing {sorted(set(RECIPE_FIELDS) - required)}, "
                f"extra {sorted(set(parameters) - set(RECIPE_FIELDS) - optional)}"
            )
        for name, (lo, hi, integral) in RECIPE_FIELDS.items():
            value = parameters[name]
            if not lo <= value <= hi or (integral and value != int(value)):
                raise ValueError(f"recipe field {name}={value} outside [{lo}, {hi}] or non-integral")
        pair_phrasing = parameters.get("pair_phrasing", 0.0)
        if pair_phrasing not in (0.0, 1.0):
            raise ValueError(f"pair_phrasing={pair_phrasing} must be 0 or 1")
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


def sample_recipe(rng: np.random.Generator, variant: str) -> SpectralRecipe:
    """Sample realistic recipe values for the given variant name."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    pick = {
        "variant": VARIANTS.index(variant),
        "n_channels": rng.integers(10, 21),
        "eog": rng.integers(0, 2),
        "reference_idx": rng.integers(0, len(REFERENCES)),
        "vocab_idx": rng.integers(0, len(CONDITION_VOCABS)),
        "code_swap": rng.integers(0, 2),
        "blocks_open": rng.integers(1, 4),
        "blocks_closed": rng.integers(1, 4),
        "extra_open": rng.integers(0, 7),
        "extra_closed": rng.integers(0, 7),
        "noise_beta": rng.uniform(0.8, 1.6),
        "sensor_uv": rng.uniform(3.0, 10.0),
        "line_hz": rng.choice([50.0, 60.0]),
        "line_uv": rng.uniform(0.0, 2.0),
        "drift_uv": rng.uniform(0.0, 3.0),
        "alpha_peak_hz": rng.uniform(8.5, 12.0),
        "alpha_uv": rng.uniform(4.0, 12.0),
        "alpha_log_ratio_db": _sample_alpha_ratio(rng),
        "matched_gain_db": rng.choice(MATCHED_GAINS_DB),
        "metadata_kind": rng.integers(1, 5) if variant == "insufficient_metadata" else 0,
        "missing_n": rng.integers(1, 3),
        "corrupt_n": 0,
        "flag_spans_n": rng.integers(1, 4),
        "sine_amp_uv": rng.uniform(2.0, 5.0),
        "sine_condition": rng.integers(0, 2),
        "blink_n": rng.integers(0, 9),
        "burst_n": rng.integers(0, 7),
        "distractor": 0,
        "distractor_label_idx": rng.integers(0, len(DISTRACTOR_LABELS)),
        "blocks_distractor": rng.integers(1, 3),
        "distractor_amp_uv": rng.uniform(2.0, 12.0),
        "relabel": 0,
        "goal_family": 0,
    }
    # The largest minimum_count a plan can request is 20; reserve enough
    # candidates that clean variants stay sufficient under either minimum.
    total_candidates = (20 + pick["extra_open"] + 4) + (20 + pick["extra_closed"] + 4)
    if variant == "artifact_windows":
        pick["corrupt_n"] = rng.integers(2, 8)
    elif variant == "insufficient_windows":
        # Reject >60% of all candidates so retention < 50% under any minimum_count.
        pick["corrupt_n"] = int(0.62 * total_candidates) + rng.integers(0, 3)
    return SpectralRecipe(values={k: float(v) for k, v in pick.items()})


def _sample_alpha_ratio(rng: np.random.Generator) -> float:
    """20*log10(amp_EC/amp_EO): mostly EC>EO, sometimes reversed or near-zero."""
    draw = rng.uniform()
    if draw < 0.70:
        return float(rng.uniform(3.0, 12.0))
    if draw < 0.90:
        return float(rng.uniform(-8.0, -1.0))
    return float(rng.uniform(-0.049, 0.049))


def build_streams(seed: int, family: str, attempt: int = 0) -> dict[str, np.random.Generator]:
    """Named independent streams; `attempt` rotates draws for self-check retries."""
    if family not in FAMILY_IDS:
        raise ValueError(f"generator only supports {sorted(FAMILY_IDS)}, got {family!r}")
    sequence = np.random.SeedSequence([seed, FAMILY_IDS[family], attempt])
    spawned = sequence.spawn(7)
    names = ("montage", "layout", "background", "alpha", "artifacts", "defects", "windows")
    return {name: np.random.default_rng(child) for name, child in zip(names, spawned, strict=True)}


def resolve_condition_codes(recipe: SpectralRecipe) -> dict[str, str]:
    """Public condition_map {code: label} implied by the recipe.

    `relabel` swaps which code carries eyes_open vs eyes_closed; a `distractor`
    adds a third code mapped to a third label. Neither touches signal bytes.
    """
    code_a, code_b, code_d = CONDITION_VOCABS[recipe.get_int("vocab_idx")]
    first, second = SEMANTIC_LABELS if not recipe.get_int("code_swap") else SEMANTIC_LABELS[::-1]
    if recipe.get_int("relabel"):
        first, second = second, first
    mapping = {code_a: first, code_b: second}
    if recipe.get_int("distractor"):
        mapping[code_d] = DISTRACTOR_LABELS[recipe.get_int("distractor_label_idx")]
    return mapping


def resolve_public_map(recipe: SpectralRecipe) -> dict[str, str] | None:
    """The public condition_map a recipe emits, honoring insufficient_metadata kinds."""
    codes = resolve_condition_codes(recipe)
    kind = recipe.get_int("metadata_kind")
    if kind == 1:
        return None
    if kind == 2:
        return {code: "eyes_open" for code in codes}
    return codes


def build_montage(recipe: SpectralRecipe, rng: np.random.Generator) -> tuple[list[str], list[str]]:
    """Pick a random channel subset/order; ROI channels present unless the variant drops them."""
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


def build_layout(
    recipe: SpectralRecipe, rng: np.random.Generator
) -> tuple[list[dict], dict[str, list[tuple[int, int]]], int, set[tuple[int, int]]]:
    """Plan non-overlapping condition spans and their protocol windows.

    Returns (spans, windows_by_label, total_samples, decoys). Each span is
    {"start", "end", "code", "label"}; windows are half-open 500-sample ranges
    anchored at span starts, keyed by condition label. Decoys are extra
    matched_power windows destined for corruption so candidate counts differ.
    """
    candidates = {label: 20 + recipe.get_int(f"extra_{label.split('_')[1]}") + 4 for label in SEMANTIC_LABELS}
    if recipe.variant == "matched_power":
        # Bank permutation requires equal window counts per condition.
        equal = max(candidates.values())
        candidates = {label: equal for label in SEMANTIC_LABELS}
    blocks = {label: recipe.get_int(f"blocks_{label.split('_')[1]}") for label in SEMANTIC_LABELS}
    code_by_label = {label: code for code, label in resolve_condition_codes(recipe).items()}
    specs: list[tuple[str, int, bool]] = []
    for label in SEMANTIC_LABELS:
        remaining = candidates[label]
        n_blocks = blocks[label]
        for block in range(n_blocks):
            take = remaining if block == n_blocks - 1 else int(rng.integers(1, remaining - (n_blocks - block - 1) + 1))
            specs.append((label, take, False))
            remaining -= take
    if recipe.variant == "matched_power":
        decoy_label = SEMANTIC_LABELS[int(rng.integers(0, 2))]
        specs.append((decoy_label, int(rng.integers(1, 4)), True))
    if recipe.get_int("distractor"):
        distractor_label = DISTRACTOR_LABELS[recipe.get_int("distractor_label_idx")]
        for _ in range(recipe.get_int("blocks_distractor")):
            specs.append((distractor_label, int(rng.integers(2, 6)), False))
    rng.shuffle(specs)
    spans: list[dict] = []
    windows: dict[str, list[tuple[int, int]]] = {}
    decoys: set[tuple[int, int]] = set()
    cursor = int(rng.integers(120, 2000))
    for label, n_windows, is_decoy in specs:
        tail = int(rng.integers(0, WINDOW_SAMPLES))
        start = cursor
        end = start + n_windows * WINDOW_SAMPLES + tail
        spans.append({"start": start, "end": end, "code": code_by_label[label], "label": label})
        for k in range(n_windows):
            window = (start + k * WINDOW_SAMPLES, start + (k + 1) * WINDOW_SAMPLES)
            windows.setdefault(label, []).append(window)
            if is_decoy:
                decoys.add(window)
        cursor = end + int(rng.integers(0, 1500))
    return spans, windows, cursor, decoys


def colored_noise(rng: np.random.Generator, n: int, beta: float) -> np.ndarray:
    """Gaussian noise with a 1/f^beta amplitude spectrum, unit RMS."""
    white = rng.standard_normal(n)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    shape = np.zeros_like(freqs)
    shape[1:] = freqs[1:] ** (-beta / 2.0)
    out = np.fft.irfft(spectrum * shape, n)
    return out / np.std(out)


def alpha_source(rng: np.random.Generator, n: int, peak_hz: float) -> np.ndarray:
    """Narrowband alpha around peak_hz with a slow waxing/waning envelope."""
    white = rng.standard_normal(n)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLING_RATE)
    mask = np.exp(-0.5 * ((freqs - peak_hz) / 1.2) ** 2)
    source = np.fft.irfft(spectrum * mask, n)
    source /= np.std(source)
    envelope = 0.6 + 0.4 * np.sin(
        2 * np.pi * rng.uniform(0.3, 0.9) * np.arange(n) / SAMPLING_RATE + rng.uniform(0, 2 * np.pi)
    )
    return source * envelope


def build_signal(
    recipe: SpectralRecipe,
    channel_names: list[str],
    spans: list[dict],
    windows: dict[str, list[tuple[int, int]]],
    decoys: set[tuple[int, int]],
    total: int,
    streams: dict[str, np.random.Generator],
) -> tuple[np.ndarray, dict]:
    """Synthesize the [channel, sample] float64 array and latent bookkeeping."""
    rng_bg, rng_alpha = streams["background"], streams["alpha"]
    n_ch = len(channel_names)
    signal = np.zeros((n_ch, total))

    if recipe.variant in ("matched_power", "unresolvable_power"):
        signal = _build_windowed_signal(recipe, channel_names, spans, windows, decoys, total, streams)
    else:
        positions = np.array([MONTAGE.get(name, (0.0, 1.2)) for name in channel_names])
        anchor = np.array([0.0, -1.0])
        alpha_weights = np.exp(-np.sum((positions - anchor) ** 2, axis=1) / (2 * 0.45**2))
        n_sources = 4
        source_pos = rng_bg.uniform(-1.0, 1.0, size=(n_sources, 2))
        mixing = np.exp(-np.sum((positions[:, None, :] - source_pos[None]) ** 2, axis=2) / (2 * 0.7**2))
        mixing /= mixing.sum(axis=1, keepdims=True) + 1e-12
        for src in range(n_sources):
            signal += mixing[:, src : src + 1] * colored_noise(rng_bg, total, recipe.get("noise_beta"))
        signal *= recipe.get("sensor_uv") * UV
        signal += rng_bg.standard_normal((n_ch, total)) * (0.4 * recipe.get("sensor_uv") * UV)
        t = np.arange(total) / SAMPLING_RATE
        signal += (recipe.get("line_uv") * UV) * np.sin(
            2 * np.pi * recipe.get("line_hz") * t + rng_bg.uniform(0, 2 * np.pi, size=(n_ch, 1))
        )
        drift = colored_noise(rng_bg, total, 2.2)
        signal += (recipe.get("drift_uv") * UV) * drift
        alpha = alpha_source(rng_alpha, total, recipe.get("alpha_peak_hz"))
        gains = np.ones(total)
        amp_closed = recipe.get("alpha_uv") * UV
        amp_open = amp_closed / (10.0 ** (recipe.get("alpha_log_ratio_db") / 20.0))
        distractor_amp = recipe.get("distractor_amp_uv") * UV
        for span in spans:
            amp = {"eyes_open": amp_open, "eyes_closed": amp_closed}.get(span["label"], distractor_amp)
            gains[span["start"] : span["end"]] = amp
        signal += (alpha * gains) * alpha_weights[:, None]
        _add_artifacts(recipe, signal, channel_names, spans, streams)

    latents = {
        "alpha_log_ratio_db": recipe.get("alpha_log_ratio_db"),
        "alpha_peak_hz": recipe.get("alpha_peak_hz"),
        "sensor_uv": recipe.get("sensor_uv"),
        "noise_beta": recipe.get("noise_beta"),
        "line_hz": recipe.get("line_hz"),
        "matched_gain_db": recipe.get("matched_gain_db"),
    }
    return signal, latents


def _build_windowed_signal(
    recipe: SpectralRecipe,
    channel_names: list[str],
    spans: list[dict],
    windows: dict[str, list[tuple[int, int]]],
    decoys: set[tuple[int, int]],
    total: int,
    streams: dict[str, np.random.Generator],
) -> np.ndarray:
    """Window-bank construction for matched_power and unresolvable_power."""
    rng = streams["windows"]
    rng_bg = streams["background"]
    n_ch = len(channel_names)
    signal = np.zeros((n_ch, total))
    # Fill gaps with quiet background so nothing outside spans looks synthetic.
    signal += rng_bg.standard_normal((n_ch, total)) * (recipe.get("sensor_uv") * UV)
    labels = list(SEMANTIC_LABELS)
    first_label = labels[0] if not recipe.get_int("sine_condition") else labels[1]
    second_label = labels[1] if not recipe.get_int("sine_condition") else labels[0]
    roi_mask = np.array([name in ROI_CHANNELS for name in channel_names])
    bank_windows = {label: [w for w in windows.get(label, []) if w not in decoys] for label in labels}
    if recipe.variant == "matched_power":
        n_win = len(bank_windows[first_label])
        if len(bank_windows[second_label]) != n_win:
            raise ValueError("matched_power requires equal window banks per condition")
        permutation = rng.permutation(n_win)
        signs = rng.choice([-1.0, 1.0], size=n_win)
        gain = 10.0 ** (recipe.get("matched_gain_db") / 20.0)
        positions = np.array([MONTAGE.get(name, (0.0, 1.2)) for name in channel_names])
        anchor = np.array([0.0, -1.0])
        alpha_weights = np.exp(-np.sum((positions - anchor) ** 2, axis=1) / (2 * 0.45**2))
        bank = np.zeros((n_ch, n_win, WINDOW_SAMPLES))
        for ch in range(n_ch):
            for k in range(n_win):
                background = colored_noise(rng, WINDOW_SAMPLES, recipe.get("noise_beta"))
                alpha = alpha_block(rng, WINDOW_SAMPLES, recipe.get("alpha_peak_hz"), recipe.get("alpha_uv"))
                bank[ch, k] = (background * recipe.get("sensor_uv") + alpha * alpha_weights[ch]) * UV
        for k, (start, end) in enumerate(bank_windows[first_label]):
            signal[:, start:end] = bank[:, k, :]
        for k, (start, end) in enumerate(bank_windows[second_label]):
            signal[:, start:end] = signs[k] * gain * bank[:, permutation[k], :]
        for start, end in decoys:
            signal[:, start:end] = rng_bg.standard_normal((n_ch, end - start)) * recipe.get("sensor_uv") * UV
        for label, ws in windows.items():
            if label not in labels:
                for start, end in ws:
                    signal[:, start:end] = rng_bg.standard_normal((n_ch, end - start)) * recipe.get("sensor_uv") * UV
        return signal
    sine_condition = first_label if recipe.variant == "unresolvable_power" else None
    for label, ws in windows.items():
        for start, end in ws:
            if label == sine_condition:
                t = np.arange(end - start)
                tone = np.sin(2 * np.pi * 1.0 * t / SAMPLING_RATE)
                signal[roi_mask, start:end] = recipe.get("sine_amp_uv") * UV * tone
                signal[~roi_mask, start:end] = (
                    rng_bg.standard_normal((int((~roi_mask).sum()), end - start)) * recipe.get("sensor_uv") * UV
                )
            else:
                signal[:, start:end] = (
                    rng_bg.standard_normal((n_ch, end - start)) * recipe.get("sensor_uv") * UV
                    + alpha_block(rng_bg, end - start, recipe.get("alpha_peak_hz"), recipe.get("alpha_uv"))
                    * np.array([1.0 if name in ROI_CHANNELS else 0.15 for name in channel_names])[:, None]
                    * UV
                )
    return signal


def alpha_block(rng: np.random.Generator, n: int, peak_hz: float, amp_uv: float) -> np.ndarray:
    """Unit-variance narrowband alpha segment scaled by amp_uv outside."""
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLING_RATE)
    mask = np.exp(-0.5 * ((freqs - peak_hz) / 1.2) ** 2)
    block = np.fft.irfft(np.fft.rfft(white) * mask, n)
    return block / np.std(block) * amp_uv


def _add_artifacts(
    recipe: SpectralRecipe,
    signal: np.ndarray,
    channel_names: list[str],
    spans: list[dict],
    streams: dict[str, np.random.Generator],
) -> None:
    """Realism artifacts on non-ROI channels only: frontal blinks, temporal muscle."""
    rng = streams["artifacts"]
    frontal = [i for i, n in enumerate(channel_names) if n in (*FRONTAL_CHANNELS, "EOG")]
    temporal = [i for i, n in enumerate(channel_names) if n in TEMPORAL_CHANNELS]
    open_regions = [(s["start"], s["end"]) for s in spans if s["label"] == "eyes_open"]
    for _ in range(recipe.get_int("blink_n")):
        if not frontal or not open_regions:
            continue
        start, end = open_regions[int(rng.integers(0, len(open_regions)))]
        center = int(rng.integers(start + 20, max(start + 21, end - 20)))
        width = rng.uniform(15, 45)
        amp = rng.uniform(100, 250) * UV
        bump = amp * np.exp(-0.5 * ((np.arange(signal.shape[1]) - center) / width) ** 2)
        for ch in frontal:
            signal[ch] += bump * rng.uniform(0.6, 1.0)
    for _ in range(recipe.get_int("burst_n")):
        if not temporal:
            continue
        length = int(rng.integers(50, 300))
        start = int(rng.integers(0, signal.shape[1] - length))
        for ch in temporal:
            signal[ch, start : start + length] += rng.standard_normal(length) * rng.uniform(15, 45) * UV


def apply_defects(
    recipe: SpectralRecipe,
    signal: np.ndarray,
    channel_names: list[str],
    spans: list[dict],
    windows: dict[str, list[tuple[int, int]]],
    decoys: set[tuple[int, int]],
    streams: dict[str, np.random.Generator],
) -> dict:
    """Inject ROI defects for the active variant; returns defect and supplied-flag records."""
    rng = streams["defects"]
    roi_idx = [i for i, name in enumerate(channel_names) if name in ROI_CHANNELS]
    defects: dict = {"channels": [], "windows": [], "kind": recipe.variant}
    supplied: dict = {"bad_channels": [], "bad_spans": []}
    all_windows = [(label, w) for label, ws in windows.items() for w in ws]
    variant = recipe.variant
    for start, end in sorted(decoys):
        corrupt_window(signal, roi_idx, start, end, "pop", rng)
        label = next(label for label, ws in windows.items() if (start, end) in ws)
        defects["windows"].append({"label": label, "start": start, "end": end, "kind": "pop"})
    if variant == "flat_channel":
        ch = int(rng.choice(roi_idx))
        signal[ch] = rng.uniform(-5, 5) * UV + rng.standard_normal(signal.shape[1]) * 0.03 * UV
        defects["channels"].append({"channel": channel_names[ch], "kind": "global_flat"})
    elif variant == "dead_channel":
        ch = int(rng.choice(roi_idx))
        signal[ch] = np.nan
        defects["channels"].append({"channel": channel_names[ch], "kind": "all_nonfinite"})
    elif variant in ("artifact_windows", "insufficient_windows"):
        n_corrupt = min(recipe.get_int("corrupt_n"), len(all_windows))
        chosen = rng.choice(len(all_windows), size=n_corrupt, replace=False)
        for idx in chosen:
            label, (start, end) = all_windows[int(idx)]
            kind = str(rng.choice(["pop", "nan", "flatline"]))
            corrupt_window(signal, roi_idx, start, end, kind, rng)
            defects["windows"].append({"label": label, "start": start, "end": end, "kind": kind})
    elif variant == "supplied_flags":
        ch = int(rng.choice(roi_idx))
        signal[ch] += rng.standard_normal(signal.shape[1]) * 12.0 * UV
        supplied["bad_channels"] = [channel_names[ch]]
        picks = rng.choice(len(all_windows), size=recipe.get_int("flag_spans_n"), replace=False)
        for idx in picks:
            label, (start, end) = all_windows[int(idx)]
            supplied["bad_spans"].append({"start": start, "end": end, "intent": "whole_window"})
        ordered = sorted(w for _, w in all_windows)
        touching_sites = []
        for start, _ in ordered:
            preceding_end = max((e for _, e in ordered if e <= start), default=0)
            if start > preceding_end:
                touching_sites.append((preceding_end, start))
        if touching_sites:
            region_end, window_start = touching_sites[int(rng.integers(0, len(touching_sites)))]
            length = int(min(window_start - region_end, rng.integers(50, 300)))
            supplied["bad_spans"].append({"start": window_start - length, "end": window_start, "intent": "touching"})
        if all_windows:
            label, (start, end) = all_windows[int(rng.integers(0, len(all_windows)))]
            supplied["bad_spans"].append(
                {"start": start + 40, "end": min(end, start + 260), "intent": "partial_overlap"}
            )
    return {"defects": defects, "supplied": supplied}


def corrupt_window(
    signal: np.ndarray, roi_idx: list[int], start: int, end: int, kind: str, rng: np.random.Generator
) -> None:
    for ch in roi_idx:
        if kind == "pop":
            step = np.zeros(end - start)
            step[10:] = rng.uniform(220, 400) * UV * rng.choice([-1.0, 1.0])
            signal[ch, start:end] += step
        elif kind == "nan":
            length = int(rng.integers(20, 60))
            signal[ch, start : start + length] = np.nan
        else:
            signal[ch, start:end] = signal[ch, start] + rng.standard_normal(end - start) * 0.05 * UV
