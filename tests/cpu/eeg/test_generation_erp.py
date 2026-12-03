import json
import re
from pathlib import Path

import numpy as np
import pytest

from projects.eeg.contracts.loading import load_public_case, load_signal
from projects.eeg.contracts.records import AnalysisPlan, CaseSpec
from projects.eeg.data.leakage import find_public_leaks
from projects.eeg.generation import cases, erp, signals
from projects.eeg.generation.cases import generate_case
from projects.eeg.generation.erp import ErpRecipe

UV = 1e-6
PRE, POST = 50, 200
MEAS = (75, 125)
FIXTURES = Path(__file__).resolve().parents[3] / "projects" / "eeg" / "fixtures" / "erp_cases.json"
ROI = erp.ROI_CHANNELS


def _plan(overrides=None, public_map=None):
    plan = {
        "protocol_id": "erp_mean_v0",
        "roi_profile": "centroparietal3",
        "contrast": ["target", "standard"],
        "condition_map": {} if public_map is None else dict(public_map),
        "minimum_count": 20,
        "apply_supplied_flags": True,
    }
    return plan | (overrides or {})


def _spec(variant="clean", seed=11, task_id="t-erp", plan_overrides=None, recipe_overrides=None):
    rng = np.random.default_rng(np.random.SeedSequence(seed + 31))
    recipe = erp.sample_erp_recipe(rng, variant)
    if recipe_overrides:
        recipe = ErpRecipe(values=recipe.values | recipe_overrides)
    public_map = erp.resolve_public_map(recipe)
    return CaseSpec(
        seed=seed,
        lineage_id=f"erp-lin-{seed}",
        split="development",
        task_id=task_id,
        family="erp_mean_contrast",
        plan=_plan(plan_overrides, public_map),
        parameters=recipe.to_parameters(),
    )


def _pp_uv(row, s, e):
    return (row[s:e].max() - row[s:e].min()) / UV


def _epoch_ok(signal, roi_idx, s):
    for ch in roi_idx:
        seg = signal[ch, s - PRE : s + POST]
        if not np.isfinite(seg).all():
            return False
        pp = _pp_uv(seg, 0, len(seg))
        if pp < 0.5 or pp > 150.0:
            return False
    return True


def _accepted(signal, roi_idx, events, code, bad_spans):
    out = []
    n = signal.shape[1]
    for e in events:
        if e.code != code:
            continue
        s = e.sample
        if s - PRE < 0 or s + POST > n:
            continue
        if not _epoch_ok(signal, roi_idx, s):
            continue
        if any(s - PRE < be and s + POST > bs for bs, be in bad_spans):
            continue
        out.append(s)
    return out


def _contrast_uv(signal, roi_idx, accepted_a, accepted_b):
    def mean_of(samples):
        vals = []
        for s in samples:
            base = signal[roi_idx, s - PRE : s].mean(axis=1)
            meas = signal[roi_idx, s + MEAS[0] : s + MEAS[1]].mean(axis=1)
            vals.append(float(np.mean(meas - base)))
        return float(np.mean(vals) / UV)

    return mean_of(accepted_a) - mean_of(accepted_b)


def _roi_idx(case):
    return [case.channel_names.index(n) for n in ROI if n in case.channel_names]


def test_erp_byte_reproducibility_and_plan_independence(tmp_path):
    for variant in ("clean", "supplied_flags", "matched_mean", "incomplete_epochs"):
        spec = _spec(variant=variant)
        digests, attempts = set(), set()
        for roi in ("centroparietal3", "parietal1"):
            for order in (["target", "standard"], ["standard", "target"]):
                for minimum in (20, 30):
                    varied = spec.model_copy(
                        update={
                            "task_id": f"t-{variant}-{roi[:3]}-{minimum}-{order[0][:3]}",
                            "plan": AnalysisPlan(
                                **_plan(
                                    {"roi_profile": roi, "contrast": order, "minimum_count": minimum},
                                    dict(spec.plan.condition_map),
                                )
                            ),
                        }
                    )
                    bundle = generate_case(varied, tmp_path)
                    digests.add(bundle.input_digest)
                    prov = json.loads(Path(bundle.provenance_ref).read_text())
                    attempts.add(prov["attempts"])
        assert len(digests) == 1 and len(attempts) == 1, f"{variant}: plan changed bytes"


# minimum_seconds/minimum_windows are spectral-only diagnostics; ERP uses the
# first seven goal families.
_ERP_GOAL_FAMILIES = signals.GOAL_FAMILIES[:7]


def test_erp_request_params_do_not_change_signal(tmp_path):
    spec = _spec()
    digests = set()
    for key, values in (
        ("goal_family", range(len(_ERP_GOAL_FAMILIES))),
        ("relabel", (0.0, 1.0)),
    ):
        for value in values:
            recipe = ErpRecipe(values=spec.parameters | {key: float(value)})
            varied = spec.model_copy(
                update={
                    "task_id": f"t-req-{key}-{str(value).replace('.', 'p')}",
                    "plan": AnalysisPlan(**_plan(public_map=erp.resolve_public_map(recipe))),
                    "parameters": recipe.to_parameters(),
                }
            )
            digests.add(generate_case(varied, tmp_path).input_digest)
    assert len(digests) == 1


def test_erp_events_well_formed(tmp_path):
    spec = _spec()
    generate_case(spec, tmp_path)
    case = load_public_case(tmp_path / "public", spec.task_id)
    samples = [e.sample for e in case.events]
    assert samples == sorted(samples)
    assert len({e.event_id for e in case.events}) == len(case.events)
    assert all(0 <= s < case.shape[1] for s in samples)
    gaps = [samples[i + 1] - samples[i] for i in range(len(samples) - 1)]
    assert min(gaps) >= 250, f"events closer than one epoch: {min(gaps)}"
    assert case.spans == []
    assert set(case.condition_map) == {e.code for e in case.events}


def test_erp_variant_properties(tmp_path):
    spec = _spec(variant="incomplete_epochs")
    generate_case(spec, tmp_path)
    case = load_public_case(tmp_path / "public", spec.task_id)
    n = case.shape[1]
    oob = [e for e in case.events if e.sample - PRE < 0 or e.sample + POST > n]
    assert oob, "incomplete_epochs produced no out-of-bounds event"

    spec = _spec(variant="insufficient_trials")
    generate_case(spec, tmp_path)
    case = load_public_case(tmp_path / "public", spec.task_id)
    signal = load_signal(tmp_path / "public", case)
    roi_idx = _roi_idx(case)
    code_by_label = {v: k for k, v in case.condition_map.items()}
    bad_spans = [(s.start, s.end) for s in case.bad_spans]
    sufficient = all(
        (cands := _accepted(signal, roi_idx, case.events, code_by_label[label], bad_spans))
        and len(cands) / max(1, sum(1 for e in case.events if e.code == code_by_label[label])) >= 0.5
        and len(cands) >= 20
        for label in erp.SEMANTIC_LABELS
    )
    assert not sufficient, "insufficient_trials left enough clean trials"

    for variant in ("flat_channel", "dead_channel"):
        spec = _spec(variant=variant)
        bundle = generate_case(spec, tmp_path)
        case = load_public_case(tmp_path / "public", spec.task_id)
        signal = load_signal(tmp_path / "public", case)
        prov = json.loads(Path(bundle.provenance_ref).read_text())
        kind = prov["injected_defects"]["channels"][0]["kind"]
        name = prov["injected_defects"]["channels"][0]["channel"]
        row = signal[case.channel_names.index(name)]
        if kind == "global_flat":
            finite = row[np.isfinite(row)]
            assert (finite.max() - finite.min()) / UV < 0.5
        else:
            assert np.isfinite(row).sum() < 2

    spec = _spec(variant="artifact_trials")
    bundle = generate_case(spec, tmp_path)
    prov = json.loads(Path(bundle.provenance_ref).read_text())
    case = load_public_case(tmp_path / "public", spec.task_id)
    signal = load_signal(tmp_path / "public", case)
    roi_idx = _roi_idx(case)
    corrupted = prov["injected_defects"]["windows"]
    assert corrupted
    for w in corrupted:
        seg_bad = any(
            not np.isfinite(signal[ch, w["start"] : w["end"]]).all()
            or _pp_uv(signal[ch], w["start"], w["end"]) > 150.0
            or _pp_uv(signal[ch], w["start"], w["end"]) < 0.5
            for ch in roi_idx
        )
        assert seg_bad, f"injected defect {w} left a clean epoch"

    for kind in (1, 2, 3, 4):
        spec = _spec(variant="insufficient_metadata", recipe_overrides={"metadata_kind": float(kind)})
        generate_case(spec, tmp_path)
        case = load_public_case(tmp_path / "public", spec.task_id)
        if kind == 1:
            assert case.condition_map is None
        elif kind == 2:
            assert set(case.condition_map.values()) == {"target"}
        elif kind == 3:
            assert case.reference is None
        else:
            assert case.channel_names is None and case.channel_types is None


def test_erp_supplied_flag_span_intents(tmp_path):
    for seed in (21, 22, 23):
        spec = _spec(variant="supplied_flags", seed=seed)
        bundle = generate_case(spec, tmp_path)
        case = load_public_case(tmp_path / "public", spec.task_id)
        prov = json.loads(Path(bundle.provenance_ref).read_text())
        epoch_ranges = [
            (e.sample - PRE, e.sample + POST)
            for e in case.events
            if case.condition_map.get(e.code) in erp.SEMANTIC_LABELS
        ]
        intents = {s["intent"]: (s["start"], s["end"]) for s in prov["supplied_flags"]["bad_spans"]}
        assert set(case.bad_channels)
        touching = intents.get("touching")
        if touching:
            assert not any(touching[0] < e and touching[1] > s for s, e in epoch_ranges)
            assert any(s == touching[1] for s, _ in epoch_ranges)
        partial = intents["partial_overlap"]
        hits = [r for r in epoch_ranges if partial[0] < r[1] and partial[1] > r[0]]
        assert len(hits) == 1 and (partial[0], partial[1]) != hits[0]


def test_erp_matched_mean_exact_delta(tmp_path):
    for delta_idx, delta in enumerate(erp.MATCHED_DELTAS_UV):
        spec = _spec(
            variant="matched_mean",
            seed=40 + delta_idx,
            recipe_overrides={"matched_delta_idx": float(delta_idx)},
        )
        generate_case(spec, tmp_path)
        case = load_public_case(tmp_path / "public", spec.task_id)
        signal = load_signal(tmp_path / "public", case)
        roi_idx = _roi_idx(case)
        code_by_label = {v: k for k, v in case.condition_map.items() if v in erp.SEMANTIC_LABELS}
        bad_spans = [(s.start, s.end) for s in case.bad_spans]
        acc = {
            label: _accepted(signal, roi_idx, case.events, code_by_label[label], bad_spans)
            for label in erp.SEMANTIC_LABELS
        }
        assert acc["target"] and len(acc["target"]) == len(acc["standard"])
        contrast = _contrast_uv(signal, roi_idx, acc["target"], acc["standard"])
        assert abs(contrast - delta) < 1e-9, f"delta {delta}: measured {contrast}"


def test_erp_measured_sign_matches_latent(tmp_path):
    found = 0
    for seed in range(60):
        spec = _spec(seed=seed + 100)
        recipe = ErpRecipe.from_parameters(spec.parameters)
        latent = recipe.get("late_diff_uv")
        if abs(latent) < 2:
            continue
        generate_case(spec, tmp_path)
        case = load_public_case(tmp_path / "public", spec.task_id)
        signal = load_signal(tmp_path / "public", case)
        roi_idx = _roi_idx(case)
        code_by_label = {v: k for k, v in case.condition_map.items()}
        acc_t = _accepted(signal, roi_idx, case.events, code_by_label["target"], [])
        acc_s = _accepted(signal, roi_idx, case.events, code_by_label["standard"], [])
        measured = _contrast_uv(signal, roi_idx, acc_t, acc_s)
        assert np.sign(measured) == np.sign(latent), f"seed {seed}: latent {latent}, measured {measured}"
        found += 1
        if found >= 8:
            break
    assert found >= 5


def test_erp_relabelled_twin(tmp_path):
    rng = np.random.default_rng(np.random.SeedSequence(52))
    recipe = erp.sample_erp_recipe(rng, "clean")
    swapped = ErpRecipe(values=recipe.values | {"relabel": 1.0})
    digests, contrasts = [], []
    for rec, task_id in ((recipe, "t-ea"), (swapped, "t-eb")):
        spec = CaseSpec(
            seed=99,
            lineage_id="erp-lin-twin",
            split="development",
            task_id=task_id,
            family="erp_mean_contrast",
            plan=_plan(public_map=erp.resolve_public_map(rec)),
            parameters=rec.to_parameters(),
        )
        digests.append(generate_case(spec, tmp_path).input_digest)
        case = load_public_case(tmp_path / "public", task_id)
        signal = load_signal(tmp_path / "public", case)
        roi_idx = _roi_idx(case)
        codes = list(case.condition_map)
        acc = {c: _accepted(signal, roi_idx, case.events, c, []) for c in codes}
        contrasts.append(_contrast_uv(signal, roi_idx, acc[codes[0]], acc[codes[1]]))
    assert digests[0] == digests[1]
    assert contrasts[0] == pytest.approx(-contrasts[1], abs=1e-9)


def test_erp_distractor(tmp_path):
    spec = _spec(recipe_overrides={"distractor": 1.0})
    bundle = generate_case(spec, tmp_path)
    case = load_public_case(tmp_path / "public", spec.task_id)
    assert len(case.condition_map) == 3
    third = set(case.condition_map.values()) - set(erp.SEMANTIC_LABELS)
    assert third <= set(erp.DISTRACTOR_LABELS) and len(third) == 1
    prov = json.loads(Path(bundle.provenance_ref).read_text())
    assert prov["intended_outcome"] == "answerable"


def test_erp_leakage_clean_and_planted(tmp_path):
    spec = _spec()
    bundle = generate_case(spec, tmp_path)
    assert find_public_leaks(tmp_path / "public", tmp_path / "private" / "provenance") == []
    case_path = tmp_path / "public" / spec.task_id / "case.json"
    case_doc = json.loads(case_path.read_text())
    prov = json.loads(Path(bundle.provenance_ref).read_text())
    leaked = repr(float(prov["latents"]["late_diff_uv"]))
    case_doc["events"][0]["code"] = f"S-{leaked}"
    case_path.write_text(json.dumps(case_doc))
    assert find_public_leaks(tmp_path / "public", tmp_path / "private" / "provenance")


_ERP_LINT_LABELS = {
    "target": ("target", "TGT"),
    "standard": ("standard", "STD"),
}
_ERP_LINT_ORDER_FORMS = (
    "{A} minus {B}",
    "{A} relative to {B}",
    "the difference of {A} minus {B}",
    "with {B} as the reference",
    "{A} - {B}",
)
_ERP_LINT_ROI = {
    "centroparietal3": (
        "centroparietal",
        "the centroparietal midline electrodes",
        "the centroparietal midline",
        "CPz, Pz and POz",
        "the CPz/Pz/POz electrodes",
        "electrodes CPz, Pz, POz",
        "CPz/Pz/POz",
        "CPz+Pz+POz",
        "CPz,Pz,POz",
    ),
    "parietal1": (
        "the single parietal midline channel Pz",
        "midline parietal (Pz)",
        "the Pz electrode",
        "electrode Pz",
        "channel Pz",
        "ch Pz",
        "Pz only",
        "Pz",
    ),
}
_ERP_LINT_MIN = {
    20: (
        "20 clean trials",
        "twenty clean trials",
        "default minimum amount of clean trials",
        "protocol's default minimum of clean trials",
        ">=20 clean trials ea",
        "protocol default minimum trials",
    ),
    30: (
        "30 clean trials",
        "thirty clean trials",
        ">=30 clean trials",
        "30 trials min each cond",
    ),
}
_ERP_LINT_FLAG_APPLY = (
    "Apply the supplied bad-channel",
    "Honor the provided artifact",
    "Use the recording's supplied quality flags",
    "Exclude channels and intervals",
    "apply supplied flags",
    "use bad-ch/bad-span flags",
)
_ERP_LINT_FLAG_IGNORE = (
    "Ignore the supplied bad-channel",
    "advisory only",
    "Do not use the supplied",
    "Disregard the recording's supplied",
    "ignore supplied flags",
    "flags advisory only",
)


def _lint_spans(goal: str, phrases) -> list:
    """All literal occurrences merged into non-overlapping regions."""
    spans = []
    for phrase in phrases:
        start = goal.find(phrase)
        while start >= 0:
            spans.append((start, start + len(phrase), phrase))
            start = goal.find(phrase, start + 1)
    spans.sort()
    merged: list = []
    for s, e, p in spans:
        if merged and s < merged[-1][1]:
            continue  # inside or overlapping the region already counted
        merged.append((s, e, p))
    return merged


def _lint_erp_goal(goal: str, plan: dict, has_flags: bool) -> None:
    tokens = [t for t in re.split(r"[^A-Za-z0-9']+", goal.lower()) if t]
    for i, cur in enumerate(tokens[1:]):
        prev = tokens[i]
        assert prev != cur, f"repeated word {cur!r} in {goal!r}"
        assert (prev, cur) != ("a", "the"), f"'a the' in {goal!r}"
    for bad in ("versus", "vs", "rel", "p300", "n400"):
        assert bad not in tokens, f"forbidden word {bad!r} in {goal!r}"
    first, second = plan["contrast"]
    candidates = []
    for form in _ERP_LINT_ORDER_FORMS:
        for a in _ERP_LINT_LABELS[first]:
            for b in _ERP_LINT_LABELS[second]:
                candidates.append(form.format(A=a, B=b))
    order_hits = {(s, e) for s, e, _ in _lint_spans(goal, candidates)}
    assert len(order_hits) == 1, f"want one order construction in {goal!r}, got {order_hits}"
    roi_spans = [
        (s, e, next(p for p, ph in _ERP_LINT_ROI.items() if x in ph))
        for s, e, x in _lint_spans(goal, sum((list(v) for v in _ERP_LINT_ROI.values()), []))
    ]
    assert len(roi_spans) == 1, f"want one ROI phrase in {goal!r}, got {roi_spans}"
    assert roi_spans[0][2] == plan["roi_profile"], f"wrong ROI in {goal!r}"
    if plan["roi_profile"] == "parietal1":
        assert "pz" in tokens, f"parietal1 goal must name Pz: {goal!r}"
    min_spans = [
        (s, e, next(m for m, ph in _ERP_LINT_MIN.items() if x in ph))
        for s, e, x in _lint_spans(goal, sum((list(v) for v in _ERP_LINT_MIN.values()), []))
    ]
    assert len(min_spans) == 1, f"want one minimum clause in {goal!r}, got {min_spans}"
    assert min_spans[0][2] == plan["minimum_count"], f"wrong minimum in {goal!r}"
    apply_hits = _lint_spans(goal, _ERP_LINT_FLAG_APPLY)
    ignore_hits = _lint_spans(goal, _ERP_LINT_FLAG_IGNORE)
    if has_flags:
        expected = apply_hits if plan["apply_supplied_flags"] else ignore_hits
        assert len(expected) == 1 and not (apply_hits and ignore_hits), f"flag clause wrong in {goal!r}"
    else:
        assert not apply_hits and not ignore_hits, f"unexpected flag clause in {goal!r}"


def test_erp_goal_lint_all_templates_and_plan_combos():
    combos = [
        (roi, order, minimum, flags)
        for roi in ("centroparietal3", "parietal1")
        for order in (["target", "standard"], ["standard", "target"])
        for minimum in (20, 30)
        for flags in (True, False)
    ]
    for family_idx, family in enumerate(_ERP_GOAL_FAMILIES):
        for template_index in range(len(cases._ERP_GOAL_TEMPLATES[family])):
            for roi, order, minimum, flags in combos:
                spec = _spec(
                    variant="supplied_flags",
                    plan_overrides={
                        "roi_profile": roi,
                        "contrast": order,
                        "minimum_count": minimum,
                        "apply_supplied_flags": flags,
                    },
                    recipe_overrides={"goal_family": float(family_idx)},
                )
                recipe = ErpRecipe.from_parameters(spec.parameters)
                goal = cases.build_goal(spec, recipe, True, template_index)
                _lint_erp_goal(goal, spec.plan.model_dump(), True)
            for roi, order, minimum, _ in combos[::2]:
                spec = _spec(
                    plan_overrides={"roi_profile": roi, "contrast": order, "minimum_count": minimum},
                    recipe_overrides={"goal_family": float(family_idx)},
                )
                recipe = ErpRecipe.from_parameters(spec.parameters)
                goal = cases.build_goal(spec, recipe, False, template_index)
                _lint_erp_goal(goal, spec.plan.model_dump(), False)


def test_erp_rejects_spectral_minimum_families(tmp_path):
    for family in ("minimum_seconds", "minimum_windows"):
        spec = _spec(
            recipe_overrides={"goal_family": float(signals.GOAL_FAMILIES.index(family))},
        )
        recipe = ErpRecipe.from_parameters(spec.parameters)
        with pytest.raises(ValueError, match="spectral-only"):
            cases.build_goal(spec, recipe, False)
        with pytest.raises(ValueError, match="spectral-only"):
            generate_case(spec, tmp_path)


def test_erp_fixture_specs_roundtrip(tmp_path):
    specs = [CaseSpec.model_validate(e) for e in json.loads(FIXTURES.read_text())]
    assert len(specs) == 20
    for spec in specs:
        generate_case(spec, tmp_path)
    assert find_public_leaks(tmp_path / "public", tmp_path / "private" / "provenance") == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
