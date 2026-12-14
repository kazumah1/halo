"""Count paired SQL successes. Execute untrusted responses only in an isolated, offline scoring container."""

import re
from collections import Counter, defaultdict
from itertools import batched

import numpy as np

from projects.eeg.lab import program_grade

LOCAL = ("base", "program", "base_demo", "program_demo")
PANELS = {"synthetic": 48, "visual": 24, "auditory": 24, "motor": 12}
EDITS = {("first", "second"): "direction", ("selected",): "site", ("feature",): "measure", ("minimum",): "count"}
FENCE = re.compile(r"```(?:sql|sqlite)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.I | re.S | re.ASCII)
DRAWS = 10000


def _strip(sql):
    if isinstance(sql, str) and (match := FENCE.fullmatch(sql.strip())) and "```" not in match[1]:
        return match[1]
    return sql


def _design(cases):
    pairs = {panel: {} for panel in PANELS}
    ids = set()
    for a, b in batched(cases, 2):
        key = a["pair"]
        name = key.split("-")[1] if key.startswith("external-") else "synthetic"
        if (
            name not in pairs
            or b["pair"] != key
            or key in pairs[name]
            or ("rows" in a) != (name != "synthetic")
            or a.keys() != b.keys()
        ):
            raise ValueError("Inconsistent case pair")
        changed = tuple(sorted(k for k in a if k not in ("id", "question") and a[k] != b[k]))
        if changed not in EDITS:
            raise ValueError("Expected a single protocol edit")
        pairs[name][key] = (EDITS[changed], a, b)
        ids.update((a["id"], b["id"]))
    edits = Counter(edit for edit, _, _ in pairs["synthetic"].values())
    if (
        any(len(pairs[k]) != n for k, n in PANELS.items())
        or len(ids) != 2 * sum(PANELS.values())
        or edits != dict.fromkeys(EDITS.values(), 12)
    ):
        raise ValueError("Incomplete or repeated cases")
    return pairs


def _index(cases, records, local=LOCAL):
    ids = {c["id"] for c in cases}
    synthetic = {c["id"] for c in cases if "rows" not in c}
    by_arm = defaultdict(lambda: defaultdict(dict))
    for row in records:
        arm, rep, key = row["arm"], row["repetition"], row["id"]
        if (
            not isinstance(arm, str)
            or not arm
            or type(rep) is not int
            or rep not in (1, 2, 3)
            or not isinstance(row["text"], (str, type(None)))
            or not isinstance(row["finish"], (str, type(None)))
            or key in by_arm[arm][rep]
        ):
            raise ValueError("Invalid or duplicate response")
        by_arm[arm][rep][key] = row
    if not set(local).issubset(by_arm):
        raise ValueError("Missing local arm")
    for arm, runs in by_arm.items():
        required = ids if arm in local else synthetic
        count = 3 if arm in local else len(runs)
        if set(runs) != set(range(1, count + 1)) or any(rows.keys() != required for rows in runs.values()):
            raise ValueError(f"Incomplete or unexpected coverage for {arm}")
    return by_arm


def _grade(case, sql):
    probes = program_grade.grade(case, sql)
    if "rows" not in case:
        return probes
    observed = program_grade.grade_rows(case, sql, case["rows"])
    return {
        **{k: probes[k] and observed[k] for k in probes},
        **{"real_" + k: v for k, v in observed.items()},
        **{"counterfactual_" + k: v for k, v in probes.items()},
    }


def _arm(pairs, runs, fence, cache):
    totals, edits, repetitions, scores = Counter(), defaultdict(Counter), defaultdict(Counter), {}
    for key, (edit, a, b) in pairs.items():
        counts = Counter()
        for rep, rows in sorted(runs.items()):
            trial = Counter(requests=2, pairs=1)
            for case in (a, b):
                row = rows[case["id"]]
                text = row["text"]
                sql = _strip(text) if fence else text
                location = (case["id"], sql)
                if location not in cache:
                    cache[location] = _grade(case, sql)
                trial.update(cache[location])
                trial.update(
                    unwrapped=sql != text,
                    truncated=row["finish"] in ("length", "max_tokens"),
                    unknown_finish=not row["finish"],
                )
            trial["complete"] = trial["solve"] == 2
            if "rows" in a:
                trial["real_complete"] = trial["real_solve"] == 2
                trial["counterfactual_complete"] = trial["counterfactual_solve"] == 2
            counts.update(trial)
            repetitions[str(rep)].update(trial)
        totals.update(counts)
        edits[edit].update(counts)
        scores[key] = counts
    return dict(totals, by_edit=dict(edits), by_repetition=dict(repetitions)), scores


def _comparisons(pairs, scores, target="program"):
    groups = defaultdict(list)
    keys = sorted(pairs)
    for i, k in enumerate(keys):
        groups[pairs[k][0]].append(i)
    rng = np.random.default_rng(0)
    draws = {edit: rng.choice(indices, (DRAWS, len(indices))) for edit, indices in sorted(groups.items())}

    def contrast(values, sample):
        return {
            "delta": float(values.mean()),
            "ci95": np.quantile(sample.mean(axis=1), [0.025, 0.975]).tolist(),
            "gained": int((values > 0).sum()),
            "lost": int((values < 0).sum()),
            "tied": int((values == 0).sum()),
        }

    effects = {}
    for baseline in ("base", "base_demo") if target == "program" else ("base", "base_demo", "program"):
        name = target + "_minus_" + baseline
        effects[name] = {}
        for metric, denom in (("complete", "pairs"), ("solve", "requests")):
            delta = np.array(
                [(scores[target][k][metric] - scores[baseline][k][metric]) / scores[baseline][k][denom] for k in keys]
            )
            result = contrast(delta, delta[np.column_stack(list(draws.values()))])
            result["by_edit"] = {edit: contrast(delta[groups[edit]], delta[sample]) for edit, sample in draws.items()}
            effects[name][metric] = result
    return effects


def summarize(cases, records, *, local=LOCAL, target="program"):
    """Aggregate complete verified archives. Keep all paired edits and repetitions in their original panels."""
    cases = list(cases)
    pairs = _design(cases)
    runs = _index(cases, records, local)
    cache = {}
    result = {"bootstrap": {"draws": DRAWS, "seed": 0, "strata": "edit", "unit": "synthetic pair"}}
    for mode in ("strict", "fence"):
        result[mode] = {}
        for name, group in pairs.items():
            arms, scores = {}, {}
            for arm in sorted(runs):
                if name == "synthetic" or arm in local:
                    arms[arm], scores[arm] = _arm(group, runs[arm], mode == "fence", cache)
            panel = {"units": len(group), "arms": arms}
            if name == "synthetic":
                panel["comparisons"] = _comparisons(group, scores, target)
            result[mode][name] = panel
    return result
