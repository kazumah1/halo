"""Synthetic requests in named EEG exports. Pass only the question to the analyst."""

from collections.abc import Iterator
from itertools import product
from random import Random
from typing import NamedTuple


class _Study(NamedTuple):
    name: str
    contrasts: tuple[tuple[str, str], ...]
    sites: tuple[str, ...]
    features: tuple[str, ...]
    unit: str


_STUDIES = (
    _Study(
        "sentence completion",
        (("expected", "unexpected"), ("related", "unrelated"), ("plausible", "anomalous")),
        ("Cz", "CP1", "CP2", "Pz"),
        ("200-300ms", "300-500ms", "500-800ms"),
        "µV",
    ),
    _Study(
        "face perception",
        (("upright", "inverted"), ("familiar", "novel"), ("neutral", "fearful")),
        ("P7", "P8", "PO7", "PO8"),
        ("P1_mean", "N170_mean", "P2_mean"),
        "µV",
    ),
    _Study(
        "working memory",
        (("load_1", "load_3"), ("delay_short", "delay_long"), ("match", "nonmatch")),
        ("Fz", "FCz", "CPz", "Pz"),
        ("theta_4_7Hz", "alpha_8_12Hz", "beta_15_25Hz"),
        "dB",
    ),
    _Study(
        "response monitoring",
        (("error", "correct"), ("fast-hit", "slow-hit"), ("post-error", "post-correct")),
        ("FC1", "FC2", "Cz", "CPz"),
        ("0-80ms", "80-150ms", "200-400ms"),
        "µV",
    ),
)
_EDITS = ("direction", "site", "measure", "count")
_REQUESTS = (
    "For the {study} paper we need one row per person. Start with {second} as the reference. "
    "Compute the change to {first} in {feature} using {sites} only. "
    "Treat changes of at most {margin} {unit} either way as within range. "
    "We need {minimum} or more retained trials per condition at every selected channel.",
    "I'm checking the {study} results. Can you pull {feature} from {sites} for everybody? "
    "A shortfall anywhere matters, even one selected electrode with under {minimum} trials in either group. "
    "Subtract {second} from {first} and allow a symmetric margin of {margin} {unit}.",
    "Analysis note for {study}\n"
    "Dead band inclusive: ±{margin} {unit}\n"
    "Contrast (left minus right): {first} vs {second}\n"
    "Channel selection: {sites}\n"
    "Feature: {feature}\n"
    "Minimum valid trial count: {minimum} per channel per condition\n"
    "Include all participants, even those who fall short.",
    "In our {study} export, compare {first} against {second} for each participant. "
    "A positive difference means {first} was larger. Use a tolerance of {margin} {unit}. "
    "Restrict the calculation to {sites} and use the column value for the {feature} feature. "
    "Check both conditions separately for at least {minimum} usable trials at each included site.",
    "Can you make a subject table for {study}? Flag counts below {minimum} at any included lead "
    "in either condition. Look only at {feature}. The electrodes to keep are {sites}. "
    "I want {first} minus {second}, with ±{margin} {unit} as the neutral interval.",
    "For {study}, rerun the participant summary with the following settings. "
    "Keep only {sites}. Set the margin to {margin} {unit} in both directions. "
    "Take the {feature} reading under {first} and deduct the corresponding reading under {second}. "
    "Require a minimum of {minimum} trials in each contributing condition and electrode combination.",
)


def cases(seed: int = 485316) -> Iterator[dict]:
    """Emit 48 adjacent pairs. Hold the wording and eligible codebook fixed inside each pair."""
    rng = Random(seed)
    schedule = list(product(range(4), range(3), range(4)))
    rng.shuffle(schedule)
    for index, (domain, block, edit) in enumerate(schedule):
        study = _STUDIES[domain]
        change = _EDITS[edit]
        pair = f"named-{seed}-{index:02d}"
        conditions = rng.sample(study.contrasts[block], 2)
        sites = rng.sample(study.sites, 4)
        features = rng.sample(study.features, 3)
        leads = rng.sample(study.sites, 4)
        measures = rng.sample(study.features, 2)
        thresholds = rng.sample((8, 12, 16, 20, 24), 2)
        margin = rng.choice(("0.10", "0.20", "0.30", "0.45", "0.60"))
        size = 1 + (block + domain + edit) % 3
        template = _REQUESTS[(3 * domain + block + edit) % 6]
        reverse = (domain + block + edit) % 2
        for arm in (0, 1):
            flip = reverse ^ int(arm and change == "direction")
            first, second = conditions[flip], conditions[1 - flip]
            selected = leads[:size]
            if arm and change == "site":
                selected[-1] = leads[size]
            feature = measures[int(arm and change == "measure")]
            minimum = thresholds[int(arm and change == "count")]
            labels = selected[0] if size == 1 else ", ".join(selected[:-1]) + " and " + selected[-1]
            question = template.format(
                study=study.name,
                first=first,
                second=second,
                sites=labels,
                feature=feature,
                minimum=minimum,
                margin=margin,
                unit=study.unit,
            )
            yield {
                "id": f"{pair}-{arm}",
                "pair": pair,
                "question": question,
                "conditions": conditions.copy(),
                "sites": sites.copy(),
                "features": features.copy(),
                "first": first,
                "second": second,
                "selected": selected,
                "feature": feature,
                "minimum": minimum,
                "margin": margin,
            }
