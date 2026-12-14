"""Synthetic paired EEG analysis requests and private scoring metadata."""

from collections.abc import Iterator
from itertools import product
from random import Random
from typing import NamedTuple


class _Design(NamedTuple):
    studies: tuple[tuple[str, str, str], ...]
    sites: tuple[str, ...]
    features: tuple[str, ...]
    unit: str


_DESIGNS = (
    _Design(
        (
            ("auditory oddball ERP", "rare tones", "standard tones"),
            ("visual ERP", "target shapes", "distractor shapes"),
            ("inhibition ERP", "go cues", "stop cues"),
        ),
        ("Fz", "Cz", "Pz", "CPz"),
        ("N1 amplitude", "N2 amplitude", "P3 amplitude"),
        "trials",
    ),
    _Design(
        (
            ("motor imagery", "imagined left taps", "imagined right taps"),
            ("motor preparation", "cued movement", "quiet rest"),
            ("grip task", "weak grip", "strong grip"),
        ),
        ("C3", "C4", "CP3", "CP4"),
        ("mu power", "low beta power", "high beta power"),
        "trials",
    ),
    _Design(
        (
            ("sleep staging", "stage N2", "stage N3"),
            ("sleep onset", "quiet wake", "stage N1"),
            ("overnight sleep", "early REM", "late REM"),
        ),
        ("F3", "F4", "C3", "C4"),
        ("delta power", "theta power", "sigma power"),
        "epochs",
    ),
    _Design(
        (
            ("steady-state flicker", "attended flashes", "ignored flashes"),
            ("checkerboard steady-state", "high contrast", "low contrast"),
            ("steady-state gratings", "vertical gratings", "horizontal gratings"),
        ),
        ("O1", "O2", "Oz", "POz"),
        ("fundamental amplitude", "second harmonic amplitude", "third harmonic amplitude"),
        "windows",
    ),
)

_CHANGES = ("direction", "site", "measure", "count")
_CONTRASTS = (
    "Report the signed difference for {first} minus {second}.",
    "Subtract the value for {second} from the value for {first}.",
    "Use {first} as the test condition and {second} as the baseline. Take test minus baseline.",
    "The reference is {second}. How far above or below that reference is the value for {first}?",
)


def _join(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def _mapping(rng: Random, prefix: str, labels: tuple[str, ...]) -> dict[str, str]:
    codes = rng.sample(range(10, 100), len(labels))
    return {label: f"{prefix}{code}" for label, code in zip(rng.sample(labels, len(labels)), codes, strict=True)}


def _key(mapping: dict[str, str]) -> str:
    return _join([f"{code} for {label}" for label, code in mapping.items()])


def cases(seed: int = 312729) -> Iterator[dict]:
    """Yield adjacent variants of 48 requests. Only question belongs in the analyst message."""
    rng = Random(seed)
    schedule = list(product(range(len(_DESIGNS)), range(3), _CHANGES))
    rng.shuffle(schedule)
    for index, (domain, study, change) in enumerate(schedule):
        design = _DESIGNS[domain]
        title, left, right = design.studies[study]
        conditions = _mapping(rng, "K", (left, right))
        sites = _mapping(rng, "E", design.sites)
        features = _mapping(rng, "M", design.features)
        key = (
            f"Our {title} export uses {_key(conditions)}. "
            f"The cap log lists {_key(sites)}. The feature codes are {_key(features)}."
        )
        offset = _CHANGES.index(change)
        # Domains two apart share wording and reverse the order in the code key.
        wording = (2 * domain + study + offset) % 4
        size = 1 + (study + offset) % 3
        leads = rng.sample(design.sites, 4)
        measure = (study + domain) % 3
        minimums = rng.sample((8, 12, 16, 20, 24), 2)
        margin = rng.choice(("0.15", "0.25", "0.40", "0.50"))
        pair = f"prog-{seed}-{index:02d}"

        for arm in range(2):
            reverse = (domain // 2 + study + offset + int(arm and change == "direction")) % 2
            first, second = reversed(conditions) if reverse else conditions
            target = list(features)[(measure + int(arm and change == "measure")) % 3]
            chosen = leads[:size]
            if arm and change == "site":
                chosen[-1] = leads[size]
            minimum = minimums[1 if arm and change == "count" else 0]
            contrast = _CONTRASTS[wording].format(first=first, second=second)
            request = f"For each subject, use {target} at {_join(chosen)} only."
            if wording < 2:
                qc = (
                    f"Require at least {minimum} usable {design.unit} at each requested electrode "
                    f"in each condition. Use a margin of {margin}."
                )
                question = f"{key} {request} {contrast} {qc}"
            else:
                qc = (
                    f"Set the margin to {margin}. Flag the subject if any requested site in either "
                    f"condition has fewer than {minimum} accepted {design.unit} for this measure."
                )
                question = f"{request} {contrast} {key} {qc}"
            yield {
                "id": f"{pair}-{arm}",
                "pair": pair,
                "question": question,
                "conditions": list(conditions.values()),
                "sites": list(sites.values()),
                "features": list(features.values()),
                "first": conditions[first],
                "second": conditions[second],
                "selected": [sites[name] for name in chosen],
                "feature": features[target],
                "minimum": minimum,
                "margin": margin,
            }
