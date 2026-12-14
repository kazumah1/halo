"""Paired analyst requests and exact references for synthetic EEG summary tables."""

from decimal import Decimal
from hashlib import sha256
from random import Random

# The third channel and the second feature provide distractors. Alpha uses both bands.
_PROTOCOLS = (
    (
        "erp",
        "P3 amplitude",
        "microvolts",
        "trials",
        ("Cz", "Pz", "Fz"),
        ("300-600ms", "180-250ms"),
        ("target", "standard"),
    ),
    (
        "alpha",
        "resting alpha power",
        "dB",
        "windows",
        ("O1", "O2", "Oz"),
        ("8-10Hz", "10-12Hz"),
        ("eyes open", "eyes closed"),
    ),
    ("mu", "motor mu power", "dB", "trials", ("C3", "C4", "Cz"), ("8-13Hz", "15-25Hz"), ("left cue", "right cue")),
)
_REQUESTS = (
    "I need the {measure} difference for {a} minus {b}. Average {sites} equally at {feature}. "
    "Require {n} or more clean {unit} in every cell used. Allow a margin of {m} {scale}.",
    "My reference condition is {b}. How far does {a} sit above or below it in {measure}? "
    "Use {feature}, split the weight evenly between {sites}, and treat deviations up to {m} {scale} as within range. "
    "A single required row below {n} usable {unit} rules out the comparison.",
    "The analysis sheet gives each of {sites} half the weight. For {feature}, subtract {b} from {a} "
    "and classify the change in {measure} with a tolerance of {m} {scale}. "
    "Check for at least {n} retained {unit} at each electrode in each condition first.",
    "Could you fill in the {measure} column for {feature}? For each of {sites}, take {a} minus {b}, "
    "then average the two differences. Use a dead band of ±{m} {scale}. "
    "Each input must have at least {n} good {unit}.",
    "Use a minimum of {n} clean {unit} per channel per condition. "
    "Our {measure} endpoint uses the mean across {sites} in {feature}. "
    "With {b} as baseline, report the signed change to {a} and apply the {m} {scale} margin.",
    "For the {measure} sensitivity check, count a difference as directional only beyond ±{m} {scale}. "
    "Use {feature} and pool {sites} with equal weights. I want {a} minus {b}. "
    "Withhold the result if any of the four contributing rows has fewer than {n} usable {unit}.",
)


def _reference(rows, first, second, sites, feature, minimum, margin):
    selected = [
        (i, row)
        for i, row in enumerate(rows, 1)
        if row["feature"] == feature and row["site"] in sites and row["condition"] in (first, second)
    ]
    cells = {(row["site"], row["condition"]): Decimal(str(row["value"])) for _, row in selected}
    if len(cells) != len(selected) or len(cells) != 2 * len(sites):
        raise ValueError("Each requested site needs one observation per condition")
    failed = [i for i, row in selected if row["n"] < minimum]
    if failed:
        return {"failed": failed, "difference": None, "decision": "insufficient"}
    diff = sum(cells[s, first] - cells[s, second] for s in sites) / len(sites)
    bound = Decimal(str(margin))
    return {
        "failed": [],
        "difference": float(diff),
        "decision": "higher" if diff > bound else "lower" if diff < -bound else "within",
    }


def _table(rng, channels, features, codes, minimum, deltas, failures):
    rows = []
    for band, feature in enumerate(features):
        # Integer tenths let the equal-weight mean land exactly on a boundary or half a tenth away.
        split = rng.choice((-1, 1)) * rng.randint(10, 29)
        changes = (deltas[band] // 2 + split, deltas[band] - deltas[band] // 2 - split, rng.randint(-40, 40))
        order = rng.sample(range(4), 4)
        for index, site in enumerate(channels):
            anchor = rng.randint(-20, 80)
            for side, condition in enumerate(codes):
                cell = index * 2 + side
                n = minimum + rng.randint(8, 30)
                if index == 2:
                    n = rng.randint(5, 54)
                elif cell in order[:failures]:
                    n = minimum - rng.randint(1, 6)
                elif cell == order[failures]:
                    n = minimum
                value = anchor if side else anchor + changes[index]
                rows.append({"condition": condition, "site": site, "feature": feature, "n": n, "value": value / 10})
    rng.shuffle(rows)
    return rows


def cases(seed: int) -> list[dict]:
    """Generate 24 pairs per family. Expose only question and rows to the model."""
    cohort = []
    for family, measure, scale, unit, channels, features, names in _PROTOCOLS:
        rng = Random(f"eeg-summary-holdout:{family}:{seed}")
        templates = list(_REQUESTS) * 4
        rng.shuffle(templates)
        for index, template in enumerate(templates):
            pair = sha256(f"{family}/{seed}/{index}".encode()).hexdigest()[:16]
            codes = rng.sample(
                [f"{c}{k}" for c in ("AX", "GA", "NV", "YK", "LS", "QW", "UB", "DK") for k in range(1, 10)], 2
            )
            i, j = rng.sample(range(2), 2)
            key = f"The log codes {names[i]} as {codes[i]} and {names[j]} as {codes[j]}."
            sites = rng.sample(channels[:2], 2)
            n = rng.randint(16, 36)
            m = rng.randint(4, 14)
            sign = (-1, 1)[index % 2]
            band = rng.randrange(2) if family == "alpha" else 0
            direction = rng.randrange(2) if family != "alpha" else 0
            plans = [(direction, band, n, m)]
            failures = 0
            magnitude = 2 * m + rng.randint(1, 14)
            # Eight pairs per edit. All four decisions occur equally often within each family.
            if index < 8:
                plans.append((direction, band, n + rng.randint(1, 7), m))
            elif index < 16:
                wide = m + rng.randint(1, 6)
                magnitude = 2 * wide if index % 4 < 2 else 2 * m + 1
                plans.append((direction, band, n, wide))
            else:
                if index in (20, 21):
                    magnitude = 0 if index == 20 else 2 * m - 1
                if index >= 22:
                    failures = index - 20
                plans.append((direction, 1 - band, n, m) if family == "alpha" else (1 - direction, band, n, m))
            delta = sign * magnitude * (-1 if direction else 1)
            deltas = [rng.randint(-50, 50), rng.randint(-50, 50)]
            deltas[band] = delta
            if family == "alpha" and index >= 16:
                deltas[1 - band] = -delta
            count_floor = n if index < 8 or failures else n + rng.randint(0, 3)
            rows = _table(rng, channels, features, codes, count_floor, deltas, failures)
            rng.shuffle(plans)
            for slot, (a, b, minimum, margin) in enumerate(plans):
                request = template.format(
                    measure=measure,
                    scale=scale,
                    unit=unit,
                    sites=" and ".join(sites),
                    feature=features[b],
                    a=names[a],
                    b=names[1 - a],
                    n=minimum,
                    m=margin / 10,
                )
                spec = {
                    "first": codes[a],
                    "second": codes[1 - a],
                    "sites": sites,
                    "feature": features[b],
                    "minimum": minimum,
                    "margin": margin / 10,
                }
                cohort.append(
                    {
                        "id": f"{pair}-{slot}",
                        "pair": pair,
                        "family": family,
                        "question": f"{key} {request}" if index % 3 else f"{request} {key}",
                        "rows": rows,
                        **spec,
                        "answer": _reference(rows, **spec),
                    }
                )
    return cohort
