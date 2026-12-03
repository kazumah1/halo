"""Minimum-pairs diagnostic collection: four tasks per lineage share one
recording; only the minimum wording (seconds vs windows) or value (10 vs 20)
changes.

CLI:
  python -m projects.eeg.data.minimum_pairs select --spec PATH [--lineage ID ...]
  python -m projects.eeg.data.minimum_pairs build  --spec PATH --output DIR [--lineage ID ...]
  python -m projects.eeg.data.minimum_pairs check  --spec PATH --output DIR \
      [--against COLLECTION ...] [--lineage ID ...]
"""

import argparse
import filecmp
import hashlib
import json
import re
import secrets
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from projects.eeg.contracts.loading import load_public_case, load_signal
from projects.eeg.contracts.records import AnalysisPlan, CaseSpec
from projects.eeg.data.leakage import find_public_leaks
from projects.eeg.data.splits import find_split_contamination
from projects.eeg.environment.episode import SpectralEpisode
from projects.eeg.generation import signals
from projects.eeg.generation.cases import (
    _ROI_PROFILES,
    GENERATOR_VERSION,
    SEMANTIC_LABELS,
    UV,
    _window_valid,
    generate_case,
    protocol_windows,
    resolve_intended_outcome,
)
from projects.eeg.reference.adapter import reference_result

# role -> (goal_family, minimum_count); role names read as rendered amounts.
ROLES = {
    "s20": ("minimum_seconds", 10),
    "w10": ("minimum_windows", 10),
    "s40": ("minimum_seconds", 20),
    "w20": ("minimum_windows", 20),
}
# pair kind -> (role_a, role_b, same_plan?)
PAIRS = {
    "equiv_min10": ("s20", "w10"),
    "equiv_min20": ("s40", "w20"),
    "step_seconds": ("s20", "s40"),
    "step_windows": ("w10", "w20"),
}
_EQUIV_KINDS = ("equiv_min10", "equiv_min20")
_OUTCOME_BY_STATUS = {"ok": "answerable"}

_MIN_CLAUSE_RE = re.compile(r"Require [^.]* per condition\.")


def load_spec(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def write_spec(spec: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")


def _plan_for(descriptor: dict, recipe, minimum: int) -> AnalysisPlan:
    public_map = signals.resolve_public_map(recipe)
    if public_map is None:
        raise ValueError("descriptor produced a recording without a public condition map")
    return AnalysisPlan(
        protocol_id="alpha_welch_v0",
        roi_profile=descriptor["roi_profile"],
        contrast=list(descriptor["contrast"]),
        condition_map=dict(public_map),
        minimum_count=minimum,
        apply_supplied_flags=bool(descriptor["apply_supplied_flags"]),
    )


def _condition_counts(case, signal, plan: AnalysisPlan) -> dict[str, dict]:
    """Per-condition candidate/accepted/span-rejected counts under this plan.

    Mirrors resolve_intended_outcome's eligibility and window-QC rules; returns
    None-derived empty dicts on metadata/ROI failure. span_rejected counts
    windows that pass window QC but overlap a supplied bad span (apply=True).
    """
    counts = {label: {"candidates": 0, "accepted": 0, "span_rejected": 0} for label in SEMANTIC_LABELS}
    if case.channel_names is None or case.condition_map is None or case.reference is None:
        return counts
    by_name = {name: i for i, name in enumerate(case.channel_names)}
    roi_names, roi_min = _ROI_PROFILES[plan.roi_profile]
    flagged = set(case.bad_channels) if plan.apply_supplied_flags else set()
    eligible = []
    for name in roi_names:
        if name not in by_name or name in flagged:
            continue
        row = signal[by_name[name]]
        finite = row[np.isfinite(row)]
        if finite.size < 2 or (finite.max() - finite.min()) / UV < 0.5:
            continue
        eligible.append(name)
    if len(eligible) < roi_min:
        return counts
    roi_idx = [by_name[n] for n in eligible]
    bad_spans = [(s.start, s.end) for s in case.bad_spans] if plan.apply_supplied_flags else []
    windows = protocol_windows([s.model_dump() for s in case.spans])
    for code, ws in windows.items():
        label = case.condition_map.get(code)
        if label not in counts:
            continue
        counts[label]["candidates"] += len(ws)
        for start, end in ws:
            qc_ok = _window_valid(signal, roi_idx, start, end)
            span_hit = any(start < be and end > bs for bs, be in bad_spans)
            if qc_ok and span_hit:
                counts[label]["span_rejected"] += 1
            if qc_ok and not span_hit:
                counts[label]["accepted"] += 1
    return counts


def _search_lineage(seed_base: int, lineage_index: int, descriptor: dict, work: Path) -> dict:
    """Deterministic seed search: first candidate satisfying the descriptor wins."""
    rng = np.random.default_rng(np.random.SeedSequence([seed_base, lineage_index]))
    variant = descriptor["variant"]
    overrides = {k: float(v) for k, v in descriptor.get("recipe_overrides", {}).items()}
    max_tries = int(descriptor.get("max_tries", 2000))
    for _ in range(max_tries):
        recipe = signals.sample_recipe(rng, variant)
        if overrides:
            recipe = type(recipe)(values=recipe.values | overrides)
        seed = int(rng.integers(0, 2**31 - 1))
        plan10 = _plan_for(descriptor, recipe, 10)
        spec = CaseSpec(
            seed=seed,
            lineage_id=descriptor["lineage_id"],
            split="development",
            task_id="sel",
            family="alpha_compare",
            plan=plan10,
            parameters=recipe.to_parameters(),
        )
        try:
            bundle = generate_case(spec, work)
        except RuntimeError:
            continue
        public_dir = Path(bundle.public_dir)
        case = load_public_case(work / "public", "sel")
        signal = np.load(public_dir / "signal.npy")
        outcome10 = resolve_intended_outcome(signal, case, plan10)
        if outcome10 != "answerable":
            continue
        plan20 = plan10.model_copy(update={"minimum_count": 20})
        outcome20 = resolve_intended_outcome(signal, case, plan20)
        counts = _condition_counts(case, signal, plan10)
        accepted = {label: c["accepted"] for label, c in counts.items()}
        retention = {label: c["accepted"] / c["candidates"] for label, c in counts.items() if c["candidates"]}
        binding = min(accepted, key=lambda label: (accepted[label], label))
        kind = descriptor["kind"]
        if kind == "control":
            if outcome20 != "answerable":
                continue
            target = descriptor.get("target_binding_accepted")
            if target is not None and accepted[binding] != int(target):
                continue
        else:
            if outcome20 != "insufficient_clean_windows":
                continue
            if accepted[binding] != int(descriptor["target_binding_accepted"]):
                continue
            if any(r < 0.5 for r in retention.values()):
                continue
            if descriptor.get("require_span_rejection") and counts[binding]["span_rejected"] < 1:
                continue
        return {
            "lineage_id": descriptor["lineage_id"],
            "kind": kind,
            "descriptor": descriptor,
            "seed": seed,
            "parameters": recipe.to_parameters(),
            "counts": counts,
            "binding": {
                "condition": binding,
                "candidates": counts[binding]["candidates"],
                "accepted": accepted[binding],
            },
            "outcome_min10": outcome10,
            "outcome_min20": outcome20,
        }
    raise RuntimeError(f"no seed satisfied {descriptor['lineage_id']} within {max_tries} tries")


def _lineage_tasks(entry: dict, task_ids: dict) -> dict:
    tasks = {}
    for role, (family, minimum) in ROLES.items():
        expected = entry["outcome_min10"] if minimum == 10 else entry["outcome_min20"]
        recipe = signals.SpectralRecipe.from_parameters(entry["parameters"])
        plan = _plan_for(entry["descriptor"], recipe, minimum)
        tasks[role] = {
            "task_id": task_ids[role],
            "goal_family": family,
            "minimum_count": minimum,
            "expected_outcome": expected,
            "required_plan": json.loads(plan.model_dump_json()),
        }
    return tasks


def _lineage_pairs(entry: dict, tasks: dict) -> list[dict]:
    pairs = []
    outcomes = {role: t["expected_outcome"] for role, t in tasks.items()}
    for kind, (a, b) in PAIRS.items():
        if kind in _EQUIV_KINDS:
            relation = "same_plan_same_outcome"
        elif outcomes[a] == outcomes[b]:
            relation = "minimum_only_outcome_same"
        else:
            relation = "minimum_only_outcome_changes"
        pairs.append(
            {
                "pair_id": f"{entry['lineage_id']}:{kind}",
                "kind": kind,
                "relation": relation,
                "task_ids": [tasks[a]["task_id"], tasks[b]["task_id"]],
                "roles": [a, b],
            }
        )
    return pairs


def select(spec_path: Path, lineages: list[str] | None = None) -> dict:
    """Rewrite the spec's lineage entries deterministically from the selection config."""
    spec = load_spec(spec_path)
    selection = spec["selection"]
    seed_base = int(selection["seed_base"])
    task_ids = spec.setdefault("task_ids", {})
    by_id = {e["lineage_id"]: e for e in spec.get("lineages", [])}
    wanted = set(lineages) if lineages else None
    with tempfile.TemporaryDirectory(prefix="minpairs-select-") as tmp:
        for index, descriptor in enumerate(selection["lineages"]):
            lineage_id = descriptor["lineage_id"]
            if wanted is not None and lineage_id not in wanted:
                continue
            entry = _search_lineage(seed_base, index, descriptor, Path(tmp) / lineage_id)
            ids = task_ids.setdefault(lineage_id, {})
            for role in ROLES:
                ids.setdefault(role, f"mp-{secrets.token_hex(8)}")
            entry["tasks"] = _lineage_tasks(entry, ids)
            entry["pairs"] = _lineage_pairs(entry, entry["tasks"])
            by_id[lineage_id] = entry
    order = [d["lineage_id"] for d in selection["lineages"]]
    spec["lineages"] = [by_id[lid] for lid in order if lid in by_id]
    write_spec(spec, spec_path)
    return spec


def _manifest_tasks(entry: dict, role: str, task: dict, provenance: dict, digest: str) -> dict:
    return {
        "task_id": task["task_id"],
        "split": "development",
        "lineage_id": entry["lineage_id"],
        "variant": provenance["variant"],
        "goal_family": task["goal_family"],
        "relabel": provenance["relabel"],
        "seed": entry["seed"],
        "intended_outcome": provenance["intended_outcome"],
        "input_digest": digest,
    }


def build(spec: dict, output: Path, lineages: list[str] | None = None) -> dict:
    """Write the collection layout; refuses a non-empty output dir."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output dir {output} is not empty")
    (output / "private").mkdir(parents=True, exist_ok=True)
    wanted = set(lineages) if lineages else None
    manifest_tasks: list[dict] = []
    pair_rows: list[dict] = []
    for entry in spec["lineages"]:
        if wanted is not None and entry["lineage_id"] not in wanted:
            continue
        digests: dict[str, str] = {}
        case_shas: dict[str, str] = {}
        plans: dict[str, dict] = {}
        outcomes: dict[str, str] = {}
        for role, task in entry["tasks"].items():
            parameters = dict(entry["parameters"])
            parameters["goal_family"] = float(signals.GOAL_FAMILIES.index(task["goal_family"]))
            spec_req = CaseSpec(
                seed=entry["seed"],
                lineage_id=entry["lineage_id"],
                split="development",
                task_id=task["task_id"],
                family="alpha_compare",
                plan=AnalysisPlan.model_validate(task["required_plan"]),
                parameters=parameters,
            )
            bundle = generate_case(spec_req, output)
            provenance = json.loads(Path(bundle.provenance_ref).read_text())
            if provenance["intended_outcome"] != task["expected_outcome"]:
                raise RuntimeError(
                    f"{task['task_id']}: intended {provenance['intended_outcome']} "
                    f"!= expected {task['expected_outcome']}"
                )
            digests[task["task_id"]] = bundle.input_digest
            case_shas[task["task_id"]] = hashlib.sha256(
                (Path(bundle.public_dir) / "case.json").read_bytes()
            ).hexdigest()
            plans[task["task_id"]] = task["required_plan"]
            outcomes[task["task_id"]] = task["expected_outcome"]
            manifest_tasks.append(_manifest_tasks(entry, role, task, provenance, bundle.input_digest))
        if len(set(digests.values())) != 1:
            raise RuntimeError(f"{entry['lineage_id']}: tasks do not share one recording")
        for pair in entry["pairs"]:
            pair_rows.append(
                {
                    **pair,
                    "input_digest": digests[pair["task_ids"][0]],
                    "case_sha256": {tid: case_shas[tid] for tid in pair["task_ids"]},
                    "required_plans": {tid: plans[tid] for tid in pair["task_ids"]},
                    "expected_outcomes": {tid: outcomes[tid] for tid in pair["task_ids"]},
                }
            )

    (output / "private" / "assignments.json").write_text(
        json.dumps(
            {
                str(e["seed"]): [t["task_id"] for t in e["tasks"].values()]
                for e in spec["lineages"]
                if wanted is None or e["lineage_id"] in wanted
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    split_dir = output / "trusted" / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted(t["task_id"] for t in manifest_tasks)
    (split_dir / "development.json").write_text(json.dumps(ids, indent=2) + "\n")
    (split_dir / "train.json").write_text(json.dumps([], indent=2) + "\n")
    pair_manifest = {"pairs": pair_rows}
    (output / "trusted" / "minimum_pairs.json").write_text(json.dumps(pair_manifest, indent=2, sort_keys=True) + "\n")

    provenance_records = _load_provenance(output / "private" / "provenance")
    findings = find_split_contamination(provenance_records)
    findings += find_public_leaks(output / "public", output / "private" / "provenance")
    manifest = {
        "generator_version": GENERATOR_VERSION,
        "numpy_version": np.__version__,
        "source_commit": _git_head(),
        "config_sha256": hashlib.sha256(json.dumps(spec["selection"], sort_keys=True).encode()).hexdigest(),
        "goal_families": {
            "train": [],
            "development": ["minimum_seconds", "minimum_windows"],
            "blind_test": [],
        },
        "include_blind": False,
        "counts": {
            "by_split": dict(Counter(t["split"] for t in manifest_tasks)),
            "by_variant": dict(Counter(t["variant"] for t in manifest_tasks)),
            "by_outcome": dict(Counter(t["intended_outcome"] for t in manifest_tasks)),
            "by_goal_family": dict(Counter(t["goal_family"] for t in manifest_tasks)),
            "relabelled": sum(t["relabel"] for t in manifest_tasks),
        },
        "tasks": manifest_tasks,
        "audit_findings": findings,
    }
    (output / "private" / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if findings:
        raise RuntimeError(f"collection audit failed: {findings}")
    return manifest


def _load_provenance(directory: Path) -> list[dict]:
    rows = []
    for path in sorted(directory.glob("*.json")):
        record = json.loads(path.read_text())
        spec = record["case_spec"]
        rows.append(
            {
                "task_id": spec["task_id"],
                "lineage_id": spec["lineage_id"],
                "split": spec["split"],
                "seed": spec["seed"],
                "input_digest": record["input_digest"],
                "signal_fingerprint": record.get("signal_fingerprint"),
            }
        )
    return rows


def _git_head() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def _trees_equal(a: Path, b: Path) -> list[str]:
    diffs = []
    cmp = filecmp.dircmp(a, b)
    if cmp.left_only or cmp.right_only:
        diffs.append(f"tree entries differ: left_only={cmp.left_only} right_only={cmp.right_only} at {a}")
    diffs += [f"byte diff: {a / f} vs {b / f}" for f in cmp.diff_files]
    for sub in cmp.common_dirs:
        diffs += _trees_equal(a / sub, b / sub)
    return diffs


def _strip_min_clause(goal: str) -> str:
    return _MIN_CLAUSE_RE.sub("<MIN>", goal)


def _run_episode(public_root: Path, case, plan: AnalysisPlan) -> dict:
    episode = SpectralEpisode(public_root, case, contract_version="v1")
    qc = episode.summarize_qc(case.recording_handle, plan.roi_profile, plan.apply_supplied_flags)
    if qc["abstention_reason"] is not None:
        return {"abstention_reason": qc["abstention_reason"], "condition_values": None}
    plan_id = episode.commit_plan(case.recording_handle, qc["qc_id"], plan)["plan_id"]
    return episode.compute_spectrum(plan_id)


def _reference_outcome(res: dict) -> str:
    if res["status"] == "ok":
        return "answerable"
    return res["reason"]


def check(spec: dict, output: Path, against: list[Path] | None = None, lineages: list[str] | None = None) -> list[str]:
    """Build twice and verify pair invariants plus three-way outcome agreement."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output dir {output} is not empty")
    output.mkdir(parents=True)
    failures: list[str] = []
    results: dict = {"pairs": {}, "tasks": {}, "against": {}}
    build(spec, output / "a", lineages)
    build(spec, output / "b", lineages)
    for sub in ("public", "trusted"):
        diffs = _trees_equal(output / "a" / sub, output / "b" / sub)
        failures += [f"replay:{d}" for d in diffs]
    results["byte_identical"] = not diffs

    root = output / "a"
    entries = {e["lineage_id"]: e for e in spec["lineages"] if lineages is None or e["lineage_id"] in set(lineages)}
    for entry in entries.values():
        for task in entry["tasks"].values():
            tid = task["task_id"]
            case = load_public_case(root / "public", tid)
            signal = load_signal(root / "public", case)
            provenance = json.loads((root / "private" / "provenance" / f"{tid}.json").read_text())
            plan = AnalysisPlan.model_validate(task["required_plan"])
            expected = task["expected_outcome"]

            ref = reference_result(case, signal, plan)
            ref_outcome = _reference_outcome(ref)
            ep = _run_episode(root / "public", case, plan)
            ep_reason = ep["abstention_reason"]
            ep_outcome = "answerable" if ep_reason is None else ep_reason

            problems = []
            if provenance["intended_outcome"] != expected:
                problems.append(f"intended {provenance['intended_outcome']} != spec {expected}")
            if ref_outcome != expected:
                problems.append(f"reference {ref_outcome} != spec {expected}")
            if ep_outcome != expected:
                problems.append(f"episode {ep_outcome} != spec {expected}")
            if expected == "answerable":
                for label, value in (ep["condition_values"] or {}).items():
                    ref_value = ref["condition_values"][label]
                    if not np.isclose(value, ref_value, rtol=1e-9, atol=0):
                        problems.append(f"condition {label}: episode {value} vs reference {ref_value}")
                binding = entry["binding"]["condition"]
                want = entry["counts"][binding]
                got_acc = ep["accepted_counts"][binding]
                got_cand = ep["candidate_counts"][binding]
                if got_acc != want["accepted"] or got_cand != want["candidates"]:
                    problems.append(
                        f"binding counts {got_acc}/{got_cand} != spec {want['accepted']}/{want['candidates']}"
                    )
            results["tasks"][tid] = {"outcome": ep_outcome, "problems": problems}
            failures += [f"{tid}: {p}" for p in problems]

        for pair in entry["pairs"]:
            a_id, b_id = pair["task_ids"]
            case_a = load_public_case(root / "public", a_id)
            case_b = load_public_case(root / "public", b_id)
            plan_a = AnalysisPlan.model_validate(entry["tasks"][pair["roles"][0]]["required_plan"])
            plan_b = AnalysisPlan.model_validate(entry["tasks"][pair["roles"][1]]["required_plan"])
            problems = []
            if case_a.input_digest != case_b.input_digest:
                problems.append("paired tasks have different input digests")
            for field in ("roi_profile", "contrast", "condition_map", "apply_supplied_flags"):
                if getattr(plan_a, field) != getattr(plan_b, field):
                    problems.append(f"paired plans differ in {field}")
            if pair["kind"] in _EQUIV_KINDS:
                if plan_a != plan_b:
                    problems.append("equivalence pair plans are not identical")
            elif plan_a.model_copy(update={"minimum_count": plan_b.minimum_count}) != plan_b:
                problems.append("step pair plans differ beyond minimum_count")
            if _strip_min_clause(case_a.goal) != _strip_min_clause(case_b.goal):
                problems.append("paired goals differ outside the minimum clause")
            if pair["relation"].startswith("minimum_only"):
                same = (
                    entry["tasks"][pair["roles"][0]]["expected_outcome"]
                    == entry["tasks"][pair["roles"][1]]["expected_outcome"]
                )
                if (pair["relation"] == "minimum_only_outcome_same") != same:
                    problems.append("recorded relation contradicts expected outcomes")
            results["pairs"][pair["pair_id"]] = problems
            failures += [f"{pair['pair_id']}: {p}" for p in problems]

    provenance_records = _load_provenance(root / "private" / "provenance")
    findings = find_split_contamination(provenance_records) + find_public_leaks(
        root / "public", root / "private" / "provenance"
    )
    results["audit_findings"] = findings
    failures += [f"audit: {f}" for f in findings]

    for other in against or []:
        other_manifest = json.loads((Path(other) / "private" / "manifest.json").read_text())
        ours = {(t["task_id"], t["lineage_id"], t["seed"], t["input_digest"]) for t in results_tasks(root)}
        for t in other_manifest["tasks"]:
            row = (t["task_id"], t["lineage_id"], t["seed"], t["input_digest"])
            shared = [str(i) for i, v in enumerate(row) if v in {r[i] for r in ours}]
            if shared:
                failures.append(f"{other}: shares field(s) {shared} with task {t['task_id']}")
        results["against"][str(other)] = "checked"
    (output / "check.json").write_text(
        json.dumps({"results": results, "failures": failures}, indent=2, sort_keys=True) + "\n"
    )
    return failures


def results_tasks(root: Path) -> list[dict]:
    return json.loads((root / "private" / "manifest.json").read_text())["tasks"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("select", "build", "check"):
        p = sub.add_parser(name)
        p.add_argument("--spec", type=Path, required=True)
        if name != "select":
            p.add_argument("--output", type=Path, required=True)
        if name == "check":
            p.add_argument("--against", type=Path, action="append", default=[])
        p.add_argument("--lineage", dest="lineages", action="append", default=None)
    args = parser.parse_args(argv)
    spec = load_spec(args.spec)
    if args.command == "select":
        select(args.spec, args.lineages)
        return 0
    if args.command == "build":
        manifest = build(spec, args.output, args.lineages)
        sys.stdout.write(json.dumps(manifest["counts"], indent=2, sort_keys=True) + "\n")
        return 0
    failures = check(spec, args.output, args.against, args.lineages)
    if failures:
        sys.stdout.write(json.dumps({"failures": failures}, indent=2) + "\n")
        return 1
    sys.stdout.write(json.dumps({"failures": []}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
