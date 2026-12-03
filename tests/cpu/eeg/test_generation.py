import json
import re
from pathlib import Path

import numpy as np
import pytest

from projects.eeg.contracts.loading import load_public_case, load_signal
from projects.eeg.contracts.records import CaseSpec, PublicCase
from projects.eeg.data.leakage import find_public_leaks
from projects.eeg.generation import cases, signals
from projects.eeg.generation.cases import export_public_case, generate_case
from projects.eeg.generation.signals import (
    ROI_CHANNELS,
    SEMANTIC_LABELS,
    SpectralRecipe,
)

WINDOW = 500
UV = 1e-6
FIXTURES = Path(__file__).resolve().parents[3] / "projects" / "eeg" / "fixtures" / "spectral_cases.json"


def _plan(overrides=None, public_map=None):
    plan = {
        "protocol_id": "alpha_welch_v0",
        "roi_profile": "posterior4",
        "contrast": ["eyes_closed", "eyes_open"],
        "condition_map": {} if public_map is None else dict(public_map),
        "minimum_count": 10,
        "apply_supplied_flags": True,
    }
    return plan | (overrides or {})


def _spec(variant="clean", seed=11, task_id="t-aa", plan_overrides=None, recipe_overrides=None):
    rng = np.random.default_rng(np.random.SeedSequence(seed + 31))
    recipe = signals.sample_recipe(rng, variant)
    if recipe_overrides:
        recipe = SpectralRecipe(values=recipe.values | recipe_overrides)
    public_map = signals.resolve_public_map(recipe)
    return CaseSpec(
        seed=seed,
        lineage_id=f"lin-{seed}",
        split="development",
        task_id=task_id,
        family="alpha_compare",
        plan=_plan(plan_overrides, public_map),
        parameters=recipe.to_parameters(),
    )


def _windows(case):
    out = {}
    for span in sorted(case.spans, key=lambda s: s.start):
        start = span.start
        while start + WINDOW <= span.end:
            out.setdefault(span.code, []).append((start, start + WINDOW))
            start += WINDOW
    return out


def _pp_uv(row, start, end):
    segment = row[start:end]
    if not np.isfinite(segment).all():
        return None
    return (segment.max() - segment.min()) / UV


def _welch_uv2(signal, roi_idx, windows):
    w = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(WINDOW) / WINDOW)
    norm = 250.0 * np.sum(w**2)
    powers = []
    for s, e in windows:
        for ch in roi_idx:
            x = signal[ch, s:e] - signal[ch, s:e].mean()
            psd = np.abs(np.fft.rfft(w * x)) ** 2 / norm
            psd[1:-1] *= 2.0
            powers.append(psd[16:26].sum() * 0.5 * 1e12)
    return float(np.mean(powers))


def test_byte_reproducible(tmp_path):
    spec = _spec()
    first = generate_case(spec, tmp_path / "a")
    second = generate_case(spec, tmp_path / "b")
    assert first.input_digest == second.input_digest
    for name in ("case.json", "signal.npy"):
        assert (Path(first.public_dir) / name).read_bytes() == (Path(second.public_dir) / name).read_bytes()
    assert Path(first.verifier_ref).read_bytes() == Path(second.verifier_ref).read_bytes()
    a_prov = json.loads(Path(first.provenance_ref).read_text())
    b_prov = json.loads(Path(second.provenance_ref).read_text())
    assert a_prov == b_prov


def test_different_seed_different_digest(tmp_path):
    a = generate_case(_spec(seed=1), tmp_path / "a")
    b = generate_case(_spec(seed=2), tmp_path / "b")
    assert a.input_digest != b.input_digest


def test_paired_requests_share_signal(tmp_path):
    spec_a = _spec(task_id="t-a1", plan_overrides={"contrast": ["eyes_closed", "eyes_open"], "minimum_count": 10})
    spec_b = spec_a.model_copy(
        update={
            "task_id": "t-b2",
            "plan": spec_a.plan.model_copy(update={"contrast": spec_a.plan.contrast[::-1], "minimum_count": 20}),
        }
    )
    first = generate_case(spec_a, tmp_path)
    second = generate_case(spec_b, tmp_path)
    assert first.input_digest == second.input_digest
    case_a = load_public_case(tmp_path / "public", "t-a1")
    case_b = load_public_case(tmp_path / "public", "t-b2")
    assert case_a.goal != case_b.goal
    assert case_a.recording_handle == "rec-t-a1" and case_b.recording_handle == "rec-t-b2"
    for name, spec in (("t-a1", spec_a), ("t-b2", spec_b)):
        verifier = json.loads((tmp_path / "trusted" / "verifier" / f"{name}.json").read_text())
        assert verifier["required_plan"] == json.loads(spec.plan.model_dump_json())


def test_public_case_contract_and_shapes(tmp_path):
    spec = _spec()
    generate_case(spec, tmp_path)
    case = load_public_case(tmp_path / "public", spec.task_id)
    signal = load_signal(tmp_path / "public", case)
    assert signal.dtype == np.float64
    assert case.sampling_rate == 250 and case.units == "V"
    assert signal.shape == tuple(case.shape)
    assert len(case.channel_names) == case.shape[0]
    assert len(case.channel_types) == case.shape[0]
    ordered = sorted(case.spans, key=lambda s: s.start)
    assert all(l.end <= r.start for l, r in zip(ordered, ordered[1:], strict=False))
    assert all(0 <= s.start < s.end <= case.shape[1] for s in case.spans)
    assert set(case.condition_map.values()) == set(SEMANTIC_LABELS)


def test_flat_channel_variant(tmp_path):
    spec = _spec(variant="flat_channel")
    bundle = generate_case(spec, tmp_path)
    prov = json.loads(Path(bundle.provenance_ref).read_text())
    target = prov["injected_defects"]["channels"][0]["channel"]
    case = load_public_case(tmp_path / "public", spec.task_id)
    signal = load_signal(tmp_path / "public", case)
    row = signal[case.channel_names.index(target)]
    finite = row[np.isfinite(row)]
    assert (finite.max() - finite.min()) / UV < 0.5


def test_dead_channel_variant(tmp_path):
    spec = _spec(variant="dead_channel")
    bundle = generate_case(spec, tmp_path)
    prov = json.loads(Path(bundle.provenance_ref).read_text())
    target = prov["injected_defects"]["channels"][0]["channel"]
    case = load_public_case(tmp_path / "public", spec.task_id)
    signal = load_signal(tmp_path / "public", case)
    assert np.isfinite(signal[case.channel_names.index(target)]).sum() < 2


def test_artifact_windows_variant(tmp_path):
    spec = _spec(variant="artifact_windows")
    bundle = generate_case(spec, tmp_path)
    prov = json.loads(Path(bundle.provenance_ref).read_text())
    case = load_public_case(tmp_path / "public", spec.task_id)
    signal = load_signal(tmp_path / "public", case)
    roi_idx = [case.channel_names.index(n) for n in ROI_CHANNELS if n in case.channel_names]
    corrupt = {(w["start"], w["end"]) for w in prov["injected_defects"]["windows"]}
    assert corrupt
    for start, end in corrupt:
        assert any(
            _pp_uv(signal[ch], start, end) is None
            or _pp_uv(signal[ch], start, end) > 150
            or _pp_uv(signal[ch], start, end) < 0.5
            for ch in roi_idx
        )
    clean_seen = 0
    for code_windows in _windows(case).values():
        for start, end in code_windows:
            if (start, end) in corrupt:
                continue
            clean_seen += 1
            assert all(0.5 <= _pp_uv(signal[ch], start, end) <= 150 for ch in roi_idx)
    assert clean_seen > 0


def test_supplied_flags_variant(tmp_path):
    spec = _spec(variant="supplied_flags")
    bundle = generate_case(spec, tmp_path)
    prov = json.loads(Path(bundle.provenance_ref).read_text())
    case = load_public_case(tmp_path / "public", spec.task_id)
    assert case.bad_channels == prov["supplied_flags"]["bad_channels"]
    assert len(case.bad_channels) == 1
    flagged = sorted((s.start, s.end) for s in case.bad_spans)
    expected = sorted((s["start"], s["end"]) for s in prov["supplied_flags"]["bad_spans"])
    assert flagged == expected
    windows = {(s, e) for ws in _windows(case).values() for s, e in ws}
    intents = {s["intent"]: (s["start"], s["end"]) for s in prov["supplied_flags"]["bad_spans"]}
    assert "whole_window" in intents
    for s in prov["supplied_flags"]["bad_spans"]:
        if s["intent"] == "whole_window":
            assert (s["start"], s["end"]) in windows
        elif s["intent"] == "touching":
            # Ends exactly at a window start and overlaps zero candidates.
            assert any(s["end"] == ws for ws, _ in windows)
            assert not any(s["start"] < we and s["end"] > ws for ws, we in windows)
        elif s["intent"] == "partial_overlap":
            overlapping = [(ws, we) for ws, we in windows if s["start"] < we and s["end"] > ws]
            assert len(overlapping) == 1
        else:
            raise AssertionError(f"unknown supplied-span intent {s['intent']!r}")
    # Injected defect labels must never leak into supplied flags.
    assert not prov["injected_defects"]["windows"]


def test_apply_supplied_flags_false_plan(tmp_path):
    # Find a seed whose supplied flag lands on an occipital ROI channel, so
    # honoring it leaves occipital2 with one eligible channel.
    spec = None
    for seed in range(200):
        candidate = _spec(
            variant="supplied_flags",
            seed=seed,
            task_id="t-flags",
            plan_overrides={"roi_profile": "occipital2", "minimum_count": 10},
        )
        bundle = generate_case(candidate, tmp_path / f"s{seed}")
        prov = json.loads(Path(bundle.provenance_ref).read_text())
        flagged = prov["supplied_flags"]["bad_channels"]
        if flagged and flagged[0] in ("O1", "O2"):
            spec = candidate
            break
    assert spec is not None, "no seed produced an occipital flagged channel"
    plan_false = spec.plan.model_copy(update={"apply_supplied_flags": False})
    spec_false = spec.model_copy(update={"task_id": "t-flags-off", "plan": plan_false})
    bundle_on = generate_case(spec, tmp_path)
    bundle_off = generate_case(spec_false, tmp_path)
    assert bundle_on.input_digest == bundle_off.input_digest
    prov_on = json.loads(Path(bundle_on.provenance_ref).read_text())
    prov_off = json.loads(Path(bundle_off.provenance_ref).read_text())
    assert prov_on["intended_outcome"] == "insufficient_roi_channels"
    assert prov_off["intended_outcome"] == "answerable"
    case_off = load_public_case(tmp_path / "public", "t-flags-off")
    assert "gnore" in case_off.goal
    verifier = json.loads((tmp_path / "trusted" / "verifier" / "t-flags-off.json").read_text())
    assert verifier["required_plan"]["apply_supplied_flags"] is False


@pytest.mark.parametrize("variant", signals.VARIANTS)
@pytest.mark.parametrize("seed", [5, 17])
def test_recording_is_plan_independent(tmp_path, variant, seed):
    base = _spec(variant=variant, seed=seed, task_id="t-p0")
    digests, attempts = set(), set()
    for i, (roi, minimum, order) in enumerate(
        (roi, mn, order)
        for roi in ("posterior4", "occipital2")
        for mn in (10, 20)
        for order in (["eyes_closed", "eyes_open"], ["eyes_open", "eyes_closed"])
    ):
        plan = base.plan.model_copy(update={"roi_profile": roi, "minimum_count": minimum, "contrast": order})
        spec = base.model_copy(update={"task_id": f"t-p{i}", "plan": plan})
        bundle = generate_case(spec, tmp_path)
        digests.add(bundle.input_digest)
        prov = json.loads(Path(bundle.provenance_ref).read_text())
        attempts.add(prov["attempts"])
    assert len(digests) == 1, "recording bytes depend on the plan"
    assert len(attempts) == 1, "synthesis attempts depend on the plan"


def test_missing_roi_channel_variant(tmp_path):
    spec = _spec(variant="missing_roi_channel", recipe_overrides={"missing_n": 2})
    bundle = generate_case(spec, tmp_path)
    prov = json.loads(Path(bundle.provenance_ref).read_text())
    case = load_public_case(tmp_path / "public", spec.task_id)
    present = [n for n in ROI_CHANNELS if n in case.channel_names]
    assert len(present) == 2
    assert prov["intended_outcome"] == "insufficient_roi_channels"


@pytest.mark.parametrize(
    "kind,check",
    [
        (1, lambda c: c.condition_map is None),
        (2, lambda c: len(set(c.condition_map.values())) == 1),
        (3, lambda c: c.reference is None),
        (4, lambda c: c.channel_names is None and c.channel_types is None),
    ],
)
def test_insufficient_metadata_variants(tmp_path, kind, check):
    spec = _spec(
        variant="insufficient_metadata",
        plan_overrides=None,
        recipe_overrides={"metadata_kind": float(kind)},
    )
    bundle = generate_case(spec, tmp_path)
    case = load_public_case(tmp_path / "public", spec.task_id)
    assert check(case)
    prov = json.loads(Path(bundle.provenance_ref).read_text())
    assert prov["intended_outcome"] == "insufficient_metadata"


def test_insufficient_windows_variant(tmp_path):
    spec = _spec(variant="insufficient_windows")
    bundle = generate_case(spec, tmp_path)
    prov = json.loads(Path(bundle.provenance_ref).read_text())
    case = load_public_case(tmp_path / "public", spec.task_id)
    signal = load_signal(tmp_path / "public", case)
    roi_idx = [case.channel_names.index(n) for n in ROI_CHANNELS if n in case.channel_names]
    insufficient = False
    for code, label in case.condition_map.items():
        candidates = _windows(case).get(code, [])
        accepted = [
            (s, e)
            for s, e in candidates
            if all(
                (_pp_uv(signal[ch], s, e) or 1e9) != 1e9 and 0.5 <= _pp_uv(signal[ch], s, e) <= 150 for ch in roi_idx
            )
        ]
        if len(accepted) < spec.plan.minimum_count or len(accepted) < 0.5 * max(1, len(candidates)):
            insufficient = True
    assert insufficient
    assert prov["intended_outcome"] == "insufficient_clean_windows"


def test_matched_power_exact_ratio(tmp_path):
    spec = _spec(variant="matched_power", recipe_overrides={"matched_gain_db": 0.5})
    bundle = generate_case(spec, tmp_path)
    prov = json.loads(Path(bundle.provenance_ref).read_text())
    gain = 10 ** (prov["recipe"]["matched_gain_db"] / 20.0)
    case = load_public_case(tmp_path / "public", spec.task_id)
    signal = load_signal(tmp_path / "public", case)
    roi_idx = [case.channel_names.index(n) for n in ROI_CHANNELS if n in case.channel_names]
    codes = list(case.condition_map)
    defect_windows = {(d["start"], d["end"]) for d in prov["injected_defects"]["windows"]}
    windows_by_code = _windows(case)
    windows_a = [w for w in windows_by_code[codes[0]] if w not in defect_windows]
    windows_b = [w for w in windows_by_code[codes[1]] if w not in defect_windows]
    assert len(windows_a) == len(windows_b) and len(windows_a) > 0
    assert len(windows_by_code[codes[0]]) != len(windows_by_code[codes[1]])
    bank_a = np.stack([signal[roi_idx[0], s:e] for s, e in windows_a])
    for s, e in windows_b:
        block_b = signal[roi_idx[0], s:e]
        matched = False
        for k in range(bank_a.shape[0]):
            for sign in (1.0, -1.0):
                if np.allclose(block_b, sign * gain * bank_a[k], rtol=1e-13, atol=1e-18):
                    matched = True
        assert matched, f"window [{s},{e}) is not a signed scaled permutation of the A bank"


def test_unresolvable_power_variant(tmp_path):
    spec = _spec(variant="unresolvable_power", seed=77)
    bundle = generate_case(spec, tmp_path)
    prov = json.loads(Path(bundle.provenance_ref).read_text())
    case = load_public_case(tmp_path / "public", spec.task_id)
    signal = load_signal(tmp_path / "public", case)
    roi_idx = [case.channel_names.index(n) for n in ROI_CHANNELS if n in case.channel_names]
    sine_label = SEMANTIC_LABELS[int(prov["recipe"]["sine_condition"])]
    sine_code = {v: k for k, v in case.condition_map.items()}[sine_label]
    windows = _windows(case)[sine_code]
    assert windows
    power = _welch_uv2(signal, roi_idx, windows)
    assert power < 1e-6
    for s, e in windows:
        for ch in roi_idx:
            pp = _pp_uv(signal[ch], s, e)
            assert pp is not None and 0.5 <= pp <= 150
    assert prov["intended_outcome"] == "unresolvable_band_power"


@pytest.mark.parametrize("seed", [3, 5, 9, 13, 21])
def test_measured_ratio_matches_latent(tmp_path, seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed + 31))
    recipe = signals.sample_recipe(rng, "clean")
    if abs(recipe.get("alpha_log_ratio_db")) < 3.0:
        pytest.skip("near-zero latent ratio")
    spec = _spec(variant="clean", seed=seed)
    generate_case(spec, tmp_path)
    case = load_public_case(tmp_path / "public", spec.task_id)
    signal = load_signal(tmp_path / "public", case)
    roi_idx = [case.channel_names.index(n) for n in ROI_CHANNELS if n in case.channel_names]
    code_by_label = {label: code for code, label in case.condition_map.items()}
    windows = _windows(case)
    power_closed = _welch_uv2(signal, roi_idx, windows[code_by_label["eyes_closed"]])
    power_open = _welch_uv2(signal, roi_idx, windows[code_by_label["eyes_open"]])
    measured_db = 10 * np.log10(power_closed / power_open)
    recipe_latent = SpectralRecipe.from_parameters(spec.parameters).get("alpha_log_ratio_db")
    assert np.sign(measured_db) == np.sign(recipe_latent)


def test_goal_states_requirements(tmp_path):
    spec = _spec(
        variant="supplied_flags",
        plan_overrides={
            "roi_profile": "occipital2",
            "contrast": ["eyes_open", "eyes_closed"],
            "minimum_count": 20,
            "apply_supplied_flags": False,
        },
    )
    generate_case(spec, tmp_path)
    case = load_public_case(tmp_path / "public", spec.task_id)
    assert "occipital" in case.goal
    assert "eyes-open relative to eyes-closed" in case.goal
    assert any(phrase in case.goal for phrase in ("40 clean seconds", "40 s of clean data", "twenty clean", ">=40 s"))
    assert any(word in case.goal for word in ("gnore", "advisory", "Do not", "Disregard"))


def test_goal_family_does_not_change_signal(tmp_path):
    spec = _spec(variant="clean")
    digests = set()
    for family in signals.GOAL_FAMILIES:
        parameters = spec.parameters | {"goal_family": float(signals.GOAL_FAMILIES.index(family))}
        varied = spec.model_copy(update={"task_id": f"t-fam-{family}", "parameters": parameters})
        bundle = generate_case(varied, tmp_path)
        digests.add(bundle.input_digest)
    assert len(digests) == 1


def test_goal_families_produce_distinct_goals(tmp_path):
    for family_idx, family in enumerate(signals.GOAL_FAMILIES):
        goals = set()
        for roi in ("posterior4", "occipital2"):
            for order in (["eyes_closed", "eyes_open"], ["eyes_open", "eyes_closed"]):
                for minimum in (10, 20):
                    for flags in (True, False):
                        spec = _spec(
                            variant="supplied_flags",
                            plan_overrides={
                                "roi_profile": roi,
                                "contrast": order,
                                "minimum_count": minimum,
                                "apply_supplied_flags": flags,
                            },
                            recipe_overrides={"goal_family": float(family_idx)},
                            task_id=f"t-{family}-{roi[:2]}-{minimum}-{flags}-{order[0][-4:]}",
                        )
                        generate_case(spec, tmp_path)
                        case = load_public_case(tmp_path / "public", spec.task_id)
                        goals.add(case.goal)
        assert len(goals) == 16, f"family {family}: only {len(goals)} distinct goals"
        flagless = set()
        for roi in ("posterior4", "occipital2"):
            for order in (["eyes_closed", "eyes_open"], ["eyes_open", "eyes_closed"]):
                for minimum in (10, 20):
                    spec = _spec(
                        variant="clean",
                        plan_overrides={
                            "roi_profile": roi,
                            "contrast": order,
                            "minimum_count": minimum,
                        },
                        recipe_overrides={"goal_family": float(family_idx)},
                        task_id=f"t-c-{family}-{roi[:2]}-{minimum}-{order[0][-4:]}",
                    )
                    generate_case(spec, tmp_path)
                    flagless.add(load_public_case(tmp_path / "public", spec.task_id).goal)
        assert len(flagless) == 8, f"family {family}: only {len(flagless)} distinct flagless goals"


def test_contrast_never_near_boundary(tmp_path):
    """No non-matched variant lands a measured contrast within 0.01 dB of ±0.1."""
    for variant, offset in (("clean", 0), ("artifact_windows", 4000), ("supplied_flags", 8000)):
        for seed in range(60):
            spec = _spec(variant=variant, seed=seed * 7 + offset)
            generate_case(spec, tmp_path)
            case = load_public_case(tmp_path / "public", spec.task_id)
            signal = load_signal(tmp_path / "public", case)
            windows_by_code = _windows(case)
            code_by_label = {v: k for k, v in case.condition_map.items() if v in SEMANTIC_LABELS}
            for roi_names in (("O1", "O2", "P3", "P4"), ("O1", "O2")):
                for apply_flags in (True, False):
                    flagged = set(case.bad_channels) if apply_flags else set()
                    eligible = []
                    for name in roi_names:
                        if name not in (case.channel_names or ()) or name in flagged:
                            continue
                        row = signal[case.channel_names.index(name)]
                        finite = row[np.isfinite(row)]
                        if finite.size < 2 or (finite.max() - finite.min()) / UV < 0.5:
                            continue
                        eligible.append(case.channel_names.index(name))
                    if not eligible:
                        continue
                    bad_spans = [(s.start, s.end) for s in case.bad_spans] if apply_flags else []
                    powers = []
                    for label in SEMANTIC_LABELS:
                        accepted = [
                            (s, e)
                            for s, e in windows_by_code.get(code_by_label.get(label), [])
                            if _window_ok(signal, eligible, s, e)
                            and not any(s < be and e > bs for bs, be in bad_spans)
                        ]
                        if not accepted:
                            powers = []
                            break
                        powers.append(_welch_uv2(signal, eligible, accepted))
                    if len(powers) != 2 or min(powers) <= 0:
                        continue
                    contrast = 10 * np.log10(powers[0] / powers[1])
                    assert abs(abs(contrast) - 0.1) >= 0.01, (
                        f"{variant} seed {spec.seed} roi {roi_names} flags {apply_flags}: "
                        f"contrast {contrast:.4f} dB sits at the ±0.1 boundary"
                    )


def _window_ok(signal, roi_idx, s, e):
    for ch in roi_idx:
        seg = signal[ch, s:e]
        if not np.isfinite(seg).all():
            return False
        pp = (seg.max() - seg.min()) / UV
        if pp < 0.5 or pp > 150.0:
            return False
    return True


_LINT_LABELS = {
    "eyes_open": ("eyes-open", "eyes open", "EO"),
    "eyes_closed": ("eyes-closed", "eyes closed", "EC"),
}
_LINT_ORDER_FORMS = (
    "{A} relative to {B}",
    "{A} with respect to {B}",
    "{A} over {B}",
    "{A} divided by {B}",
    "the ratio of {A} to {B}",
    "with {B} as the reference",
    "{A}/{B}",
)
_LINT_ROI = {
    "posterior4": (
        "posterior",
        "the posterior electrodes",
        "the posterior ROI",
        "O1, O2, P3 and P4",
        "the O1/O2/P3/P4 channels",
        "electrodes O1, O2, P3, P4",
        "O1/O2/P3/P4",
        "O1+O2+P3+P4",
        "O1,O2,P3,P4",
    ),
    "occipital2": (
        "occipital",
        "the occipital electrodes",
        "the occipital ROI",
        "O1 and O2",
        "the O1/O2 channels",
        "electrodes O1 and O2",
        "O1/O2",
        "O1+O2",
        "O1,O2",
    ),
}
_LINT_MIN = {
    10: (
        "20 clean seconds",
        "20 s of clean data",
        "10 clean windows",
        "ten clean 2-second windows",
        "default minimum amount of clean data",
        "protocol's default minimum of clean data",
        "protocol default minimum",
        ">=20 s clean per cond",
        ">=10 clean 2-s win ea",
    ),
    20: (
        "40 clean seconds",
        "40 s of clean data",
        ">=40 s of clean data",
        "twenty clean 2-second windows",
        "20 clean windows",
        "40 seconds or more of clean data",
        "40 s minimum of clean data",
        ">=40 s clean per cond",
        ">=20 clean 2-s win ea",
        "40 s min each condition",
    ),
}
_LINT_FLAG_APPLY = (
    "Apply the supplied bad-channel",
    "Honor the provided artifact",
    "Use the recording's supplied quality flags",
    "Exclude channels and intervals",
    "apply supplied flags",
    "use bad-ch/bad-span flags",
)
_LINT_FLAG_IGNORE = (
    "Ignore the supplied bad-channel",
    "advisory only",
    "Do not use the supplied",
    "Disregard the recording's supplied",
    "ignore supplied flags",
    "flags advisory only",
)


def _lint_spans(goal: str, phrases) -> list[tuple[int, int, str]]:
    """All literal occurrences, dropping ones strictly inside another match."""
    spans = []
    for phrase in phrases:
        start = goal.find(phrase)
        while start >= 0:
            spans.append((start, start + len(phrase), phrase))
            start = goal.find(phrase, start + 1)
    keep = []
    for i, (s, e, p) in enumerate(spans):
        if not any(i != j and os <= s and oe >= e and (os, oe) != (s, e) for j, (os, oe, _) in enumerate(spans)):
            keep.append((s, e, p))
    return keep


def _lint_goal(goal: str, plan: dict, has_flags: bool) -> None:
    tokens = [t for t in re.split(r"[^A-Za-z0-9']+", goal.lower()) if t]
    for i, cur in enumerate(tokens[1:]):
        prev = tokens[i]
        assert prev != cur, f"repeated word {cur!r} in {goal!r}"
        assert (prev, cur) != ("a", "the"), f"'a the' in {goal!r}"
    for bad in ("versus", "vs", "rel"):
        assert bad not in tokens, f"ambiguous order word {bad!r} in {goal!r}"

    first, second = plan["contrast"]
    order_hits = set()
    for form in _LINT_ORDER_FORMS:
        for a in _LINT_LABELS[first]:
            for b in _LINT_LABELS[second]:
                order_hits |= {(s, e) for s, e, _ in _lint_spans(goal, (form.format(A=a, B=b),))}
    assert len(order_hits) == 1, f"want exactly one order construction in {goal!r}, got {order_hits}"

    roi_spans = [
        (s, e, next(profile for profile, phrases in _LINT_ROI.items() if p in phrases))
        for s, e, p in _lint_spans(goal, sum((list(v) for v in _LINT_ROI.values()), []))
    ]
    assert len(roi_spans) == 1, f"want exactly one ROI phrase in {goal!r}, got {roi_spans}"
    assert roi_spans[0][2] == plan["roi_profile"], f"wrong ROI in {goal!r}"

    min_spans = [
        (s, e, next(minimum for minimum, phrases in _LINT_MIN.items() if p in phrases))
        for s, e, p in _lint_spans(goal, sum((list(v) for v in _LINT_MIN.values()), []))
    ]
    assert len(min_spans) == 1, f"want exactly one minimum clause in {goal!r}, got {min_spans}"
    assert min_spans[0][2] == plan["minimum_count"], f"wrong minimum in {goal!r}"

    apply_hits = _lint_spans(goal, _LINT_FLAG_APPLY)
    ignore_hits = _lint_spans(goal, _LINT_FLAG_IGNORE)
    if has_flags:
        expected = apply_hits if plan["apply_supplied_flags"] else ignore_hits
        assert len(expected) == 1 and not (apply_hits and ignore_hits), f"flag clause wrong in {goal!r}"
    else:
        assert not apply_hits and not ignore_hits, f"unexpected flag clause in {goal!r}"


def test_goal_lint_all_templates_and_plan_combos():
    combos = [
        (roi, order, minimum, flags)
        for roi in ("posterior4", "occipital2")
        for order in (["eyes_closed", "eyes_open"], ["eyes_open", "eyes_closed"])
        for minimum in (10, 20)
        for flags in (True, False)
    ]
    for family_idx, family in enumerate(signals.GOAL_FAMILIES):
        for template_index in range(len(cases._GOAL_TEMPLATES[family])):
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
                recipe = SpectralRecipe.from_parameters(spec.parameters)
                goal = cases.build_goal(spec, recipe, True, template_index)
                _lint_goal(goal, spec.plan.model_dump(), True)
                # Window-count wording is exclusive to minimum_windows.
                assert ("clean windows" in goal) == (family == "minimum_windows")
            for roi, order, minimum, _ in combos[::2]:
                spec = _spec(
                    variant="clean",
                    plan_overrides={"roi_profile": roi, "contrast": order, "minimum_count": minimum},
                    recipe_overrides={"goal_family": float(family_idx)},
                )
                recipe = SpectralRecipe.from_parameters(spec.parameters)
                goal = cases.build_goal(spec, recipe, False, template_index)
                _lint_goal(goal, spec.plan.model_dump(), False)


# Held-out surface markers copied from Claude's projects/eeg/evaluation/phrasings.py
# (origin/agent/claude-evaluation): word-boundary tokens plus literal phrases.
_HELDOUT_MARKER_TOKENS = ("over", "minus", "exceed", "pair", "quartet", "four", "two", "window", "windows")
_HELDOUT_MARKER_CHANNELS = ("o1", "o2", "p3", "p4")
_HELDOUT_MARKER_PHRASES = (
    "compare with",
    "closed-eyes rest",
    "open-eyes rest",
    "mark as bad",
    "marks as unreliable",
    "annotations mark",
)
_TRAIN_FAMILIES = ("direct", "lab_request")


def _assert_no_heldout_markers(goal: str) -> None:
    tokens = [t for t in re.split(r"[^A-Za-z0-9']+", goal.lower()) if t]
    for marker in _HELDOUT_MARKER_TOKENS:
        assert marker not in tokens, f"held-out marker {marker!r} in {goal!r}"
    for ch in _HELDOUT_MARKER_CHANNELS:
        assert ch not in tokens, f"channel token {ch!r} in {goal!r}"
    for phrase in _HELDOUT_MARKER_PHRASES:
        assert phrase not in goal.lower(), f"held-out phrase {phrase!r} in {goal!r}"
    assert "?" not in goal, f"question form in train goal {goal!r}"


def test_train_family_goals_have_no_heldout_markers():
    combos = [
        (roi, order, minimum, flags)
        for roi in ("posterior4", "occipital2")
        for order in (["eyes_closed", "eyes_open"], ["eyes_open", "eyes_closed"])
        for minimum in (10, 20)
        for flags in (True, False)
    ]
    for family in _TRAIN_FAMILIES:
        family_idx = signals.GOAL_FAMILIES.index(family)
        for template_index in range(len(cases._GOAL_TEMPLATES[family])):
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
                recipe = SpectralRecipe.from_parameters(spec.parameters)
                goal = cases.build_goal(spec, recipe, True, template_index)
                _assert_no_heldout_markers(goal)
            for roi, order, minimum, _ in combos[::2]:
                spec = _spec(
                    variant="clean",
                    plan_overrides={"roi_profile": roi, "contrast": order, "minimum_count": minimum},
                    recipe_overrides={"goal_family": float(family_idx)},
                )
                recipe = SpectralRecipe.from_parameters(spec.parameters)
                goal = cases.build_goal(spec, recipe, False, template_index)
                _assert_no_heldout_markers(goal)


def test_dev_config_train_split_uses_only_train_families():
    config = json.loads(
        (
            Path(__file__).resolve().parents[3] / "projects" / "eeg" / "data" / "configs" / "spectral_dev_v1.json"
        ).read_text()
    )
    assert set(config["goal_families"]["train"]) == set(_TRAIN_FAMILIES)
    held_out = set(signals.GOAL_FAMILIES) - set(_TRAIN_FAMILIES)
    assert not set(config["goal_families"]["train"]) & held_out


def test_relabelled_twin(tmp_path):
    rng = np.random.default_rng(np.random.SeedSequence(51))
    recipe = signals.sample_recipe(rng, "clean")
    base_map = signals.resolve_public_map(recipe)
    swapped_recipe = SpectralRecipe(values=recipe.values | {"relabel": 1.0})
    swapped_map = signals.resolve_public_map(swapped_recipe)
    assert set(swapped_map) == set(base_map)
    assert swapped_map != base_map
    bundles = []
    for rec, task_id in ((recipe, "t-twin-a"), (swapped_recipe, "t-twin-b")):
        plan = _plan(public_map=signals.resolve_public_map(rec))
        spec = CaseSpec(
            seed=99,
            lineage_id="lin-twin",
            split="development",
            task_id=task_id,
            family="alpha_compare",
            plan=plan,
            parameters=rec.to_parameters(),
        )
        bundles.append(generate_case(spec, tmp_path))
    assert bundles[0].input_digest == bundles[1].input_digest
    contrasts = []
    for task_id in ("t-twin-a", "t-twin-b"):
        case = load_public_case(tmp_path / "public", task_id)
        signal = load_signal(tmp_path / "public", case)
        roi_idx = [case.channel_names.index(n) for n in ROI_CHANNELS if n in case.channel_names]
        codes = list(case.condition_map)
        windows = _windows(case)
        p_first = _welch_uv2(signal, roi_idx, windows[codes[0]])
        p_second = _welch_uv2(signal, roi_idx, windows[codes[1]])
        contrasts.append(10 * np.log10(p_first / p_second))
    assert contrasts[0] == pytest.approx(-contrasts[1], abs=1e-9)


def test_distractor_condition(tmp_path):
    spec = _spec(variant="clean", recipe_overrides={"distractor": 1.0})
    bundle = generate_case(spec, tmp_path)
    case = load_public_case(tmp_path / "public", spec.task_id)
    assert len(case.condition_map) == 3
    distractor_labels = set(signals.DISTRACTOR_LABELS)
    third = set(case.condition_map.values()) - set(SEMANTIC_LABELS)
    assert third <= distractor_labels and len(third) == 1
    distractor_codes = {c for c, v in case.condition_map.items() if v in distractor_labels}
    assert any(s.code in distractor_codes for s in case.spans)
    prov = json.loads(Path(bundle.provenance_ref).read_text())
    assert prov["intended_outcome"] == "answerable"


def test_fixture_specs_roundtrip(tmp_path):
    specs = [CaseSpec.model_validate(e) for e in json.loads(FIXTURES.read_text())]
    assert len(specs) == 20
    for spec in specs:
        bundle = generate_case(spec, tmp_path)
        load_public_case(tmp_path / "public", spec.task_id)
        assert bundle.input_digest
    assert not find_public_leaks(tmp_path / "public", tmp_path / "private" / "provenance")
    variants = {
        json.loads((tmp_path / "private" / "provenance" / f"{s.task_id}.json").read_text())["variant"] for s in specs
    }
    assert variants == set(signals.VARIANTS)


def test_export_public_case(tmp_path):
    spec = _spec()
    bundle = generate_case(spec, tmp_path / "gen")
    exported = export_public_case(bundle, tmp_path / "export")
    assert isinstance(exported, PublicCase)
    dest = tmp_path / "export" / spec.task_id
    assert sorted(p.name for p in dest.iterdir()) == ["case.json", "signal.npy"]
    export_public_case(bundle, tmp_path / "export")  # identical re-export is idempotent
    (dest / "case.json").write_text("{}")
    with pytest.raises(ValueError):
        export_public_case(bundle, tmp_path / "export")


def test_leakage_audit_finds_planted_leaks(tmp_path):
    spec = _spec(variant="supplied_flags")
    generate_case(spec, tmp_path)
    provenance_root = tmp_path / "private" / "provenance"
    public = tmp_path / "public"
    assert not find_public_leaks(public, provenance_root)

    seed_leak = tmp_path / "seeded"
    spec_seed = _spec(task_id="t-seed", seed=1234567)
    generate_case(spec_seed, seed_leak)
    case_path = seed_leak / "public" / "t-seed" / "case.json"
    data = json.loads(case_path.read_text())
    data["goal"] = f"seed is {spec_seed.seed}"
    case_path.write_text(json.dumps(data))
    assert any("seed" in f for f in find_public_leaks(seed_leak / "public", seed_leak / "private" / "provenance"))

    extra = tmp_path / "extra"
    generate_case(_spec(task_id="t-extra"), extra)
    (extra / "public" / "t-extra" / "notes.txt").write_text("hi")
    assert any("unexpected file" in f for f in find_public_leaks(extra / "public", extra / "private" / "provenance"))

    defect = tmp_path / "defect"
    spec_d = _spec(variant="flat_channel", task_id="t-defect")
    bundle_d = generate_case(spec_d, defect)
    prov_d = json.loads(Path(bundle_d.provenance_ref).read_text())
    bad_name = prov_d["injected_defects"]["channels"][0]["channel"]
    case_path = defect / "public" / "t-defect" / "case.json"
    data = json.loads(case_path.read_text())
    data["bad_channels"] = [bad_name]
    case_path.write_text(json.dumps(data))
    assert any("bad_channels" in f for f in find_public_leaks(defect / "public", defect / "private" / "provenance"))

    handle = tmp_path / "handle"
    spec_h = _spec(variant="dead_channel", task_id="t-handle")
    generate_case(spec_h, handle)
    case_path = handle / "public" / "t-handle" / "case.json"
    data = json.loads(case_path.read_text())
    data["recording_handle"] = "rec-dead_channel"
    case_path.write_text(json.dumps(data))
    assert any("variant" in f for f in find_public_leaks(handle / "public", handle / "private" / "provenance"))

    paths = tmp_path / "paths"
    generate_case(_spec(task_id="t-path"), paths)
    case_path = paths / "public" / "t-path" / "case.json"
    data = json.loads(case_path.read_text())
    data["recording_handle"] = "/abs/path/rec"
    case_path.write_text(json.dumps(data))
    assert any("path" in f for f in find_public_leaks(paths / "public", paths / "private" / "provenance"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
