"""Collection builder: lineage splits first, then per-request cases plus a manifest.

CLI: python -m projects.eeg.data.collection --config CONFIG --output DIR
      [--assignments FILE] [--include-blind] [--n-lineages N]
"""

import argparse
import hashlib
import json
import secrets
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import AnalysisPlan, CaseBundle, CaseSpec
from projects.eeg.data.leakage import find_public_leaks
from projects.eeg.data.minimum_pairs import _condition_counts
from projects.eeg.data.splits import assign_splits, find_split_contamination
from projects.eeg.generation import erp, signals
from projects.eeg.generation.cases import generate_case, resolve_intended_outcome

_REQUIRED_CONFIG_KEYS = {
    "family",
    "master_seed",
    "n_lineages",
    "variant_weights",
    "requests_per_lineage",
    "split_seed",
    "goal_families",
    "twin_fraction",
    "distractor_fraction",
}

_FAMILIES = {
    "alpha_compare": {
        "lineage_prefix": "lin-",
        "labels": signals.SEMANTIC_LABELS,
        "roi_profiles": ("posterior4", "occipital2"),
        "minima": (10, 20),
        "protocol_id": "alpha_welch_v0",
        "sample_recipe": signals.sample_recipe,
        "resolve_public_map": signals.resolve_public_map,
        "variant_table": signals.VARIANTS,
        "generator_version": signals.GENERATOR_VERSION,
    },
    "erp_mean_contrast": {
        "lineage_prefix": "erp-lin-",
        "labels": erp.SEMANTIC_LABELS,
        "roi_profiles": ("centroparietal3", "parietal1"),
        "minima": (20, 30),
        "protocol_id": "erp_mean_v0",
        "sample_recipe": erp.sample_erp_recipe,
        "resolve_public_map": erp.resolve_public_map,
        "variant_table": erp.VARIANTS,
        "generator_version": erp.GENERATOR_VERSION,
    },
}

_OPTIONAL_CONFIG_KEYS = {"count_boundary"}
_CB_VARIANT = "artifact_windows"
_CB_SEED_SPAWN = 4  # candidates drawn per try budget comes from config max_search
_SUPPLEMENTAL_SPEC = Path(__file__).resolve().parents[1] / "fixtures" / "minimum_pairs.json"


def _validate_count_boundary(cb: dict | None, config: dict, fam: dict) -> dict | None:
    if cb is None:
        return None
    if config["family"] != "alpha_compare":
        raise ValueError("count_boundary is spectral-only; ERP configs must not set it")
    train = set(config["goal_families"].get("train") or [])
    if not set(cb["families"]) <= train:
        raise ValueError(f"count_boundary families {sorted(cb['families'])} must be a subset of train families")
    if not all(12 <= int(v) <= 19 for v in cb["binding_accepted"]):
        raise ValueError("count_boundary binding_accepted values must be within 12..19")
    return {
        "lineages": int(cb["lineages"]),
        "seed": int(cb["seed"]),
        "binding_accepted": [int(v) for v in cb["binding_accepted"]],
        "families": list(cb["families"]),
        "max_search": int(cb["max_search"]),
    }


def _cb_search(
    rng: np.random.Generator,
    fam: dict,
    target: int,
    family_name: str,
    max_search: int,
    work: Path,
    lineage_id: str,
) -> dict:
    """Deterministic search: first candidate satisfying the count-boundary criteria."""
    for attempt in range(1, max_search + 1):
        recipe = fam["sample_recipe"](rng, _CB_VARIANT)
        recipe = type(recipe)(
            values=recipe.values
            | {
                "extra_open": 0.0,
                "extra_closed": 0.0,
                "corrupt_n": float(rng.integers(9, 27)),
            }
        )
        seed = int(rng.integers(0, 2**31 - 1))
        public_map = fam["resolve_public_map"](recipe)
        contrast = list(fam["labels"])
        if rng.integers(0, 2):
            contrast.reverse()
        plan10 = AnalysisPlan(
            protocol_id=fam["protocol_id"],
            roi_profile=str(rng.choice(fam["roi_profiles"])),
            contrast=contrast,
            condition_map=dict(public_map),
            minimum_count=10,
            apply_supplied_flags=True,
        )
        spec = CaseSpec(
            seed=seed,
            lineage_id=lineage_id,
            split="train",
            task_id="cb-search",
            family="alpha_compare",
            plan=plan10,
            parameters=recipe.to_parameters(),
        )
        try:
            bundle = generate_case(spec, work)
        except RuntimeError:
            continue
        case = load_public_case(work / "public", "cb-search")
        signal = np.load(Path(bundle.public_dir) / "signal.npy")
        if resolve_intended_outcome(signal, case, plan10) != "answerable":
            continue
        plan20 = plan10.model_copy(update={"minimum_count": 20})
        if resolve_intended_outcome(signal, case, plan20) != "insufficient_clean_windows":
            continue
        counts = _condition_counts(case, signal, plan10)
        accepted = {label: c["accepted"] for label, c in counts.items()}
        binding = min(accepted, key=lambda label: (accepted[label], label))
        if accepted[binding] != target:
            continue
        if any(c["candidates"] == 0 or c["accepted"] / c["candidates"] < 0.5 for c in counts.values()):
            continue
        return {
            "seed": seed,
            "recipe": recipe,
            "plan": plan10,
            "counts": counts,
            "binding": binding,
            "attempts": attempt,
        }
    raise RuntimeError(f"count-boundary search exhausted {max_search} candidates for {lineage_id}")


def _supplemental_seeds_and_ids() -> tuple[set, set]:
    """Seeds and task ids of the committed minimum-pairs supplemental spec."""
    if not _SUPPLEMENTAL_SPEC.exists():
        return set(), set()
    spec = json.loads(_SUPPLEMENTAL_SPEC.read_text())
    seeds, task_ids = set(), set()
    for entry in spec.get("lineages", []):
        if "seed" in entry:
            seeds.add(int(entry["seed"]))
        for task in entry.get("tasks", {}).values():
            task_ids.add(task["task_id"])
    return seeds, task_ids


def _build_count_boundary(
    cb: dict, config: dict, fam: dict, output: Path, assignments: dict, manifest_tasks: list, default_seeds: set[int]
) -> None:
    """Generate cb lineages into an already-prepared output dir (split forced to train)."""
    sup_seeds, sup_task_ids = _supplemental_seeds_and_ids()
    spawned = np.random.SeedSequence(cb["seed"]).spawn(cb["lineages"])
    with tempfile.TemporaryDirectory(prefix="cb-search-") as tmp:
        for index, child in enumerate(spawned):
            lineage_id = f"cb-lin-{index + 1:04d}"
            target = cb["binding_accepted"][index % len(cb["binding_accepted"])]
            rng = np.random.default_rng(child)
            family_name = str(rng.choice(cb["families"]))
            found = _cb_search(rng, fam, target, family_name, cb["max_search"], Path(tmp) / lineage_id, lineage_id)
            seed = found["seed"]
            if seed in default_seeds or seed in sup_seeds:
                raise RuntimeError(f"count-boundary seed {seed} collides with an existing lineage")
            task_ids = assignments.setdefault(f"cb-{lineage_id}", [])
            while len(task_ids) < 2:
                task_ids.append(f"t-{secrets.token_hex(8)}")
            if set(task_ids[:2]) & sup_task_ids:
                raise RuntimeError(f"count-boundary task ids collide with the supplemental spec: {task_ids[:2]}")
            family_idx = signals.GOAL_FAMILIES.index(family_name)
            parameters = found["recipe"].to_parameters() | {"goal_family": float(family_idx), "pair_phrasing": 1.0}
            plans = [found["plan"], found["plan"].model_copy(update={"minimum_count": 20})]
            for request_idx, plan in enumerate(plans):
                spec = CaseSpec(
                    seed=seed,
                    lineage_id=lineage_id,
                    split="train",
                    task_id=task_ids[request_idx],
                    family="alpha_compare",
                    plan=plan,
                    parameters=parameters,
                )
                bundle = _generate_resumable(spec, output)
                provenance = json.loads(Path(bundle.provenance_ref).read_text())
                manifest_tasks.append(
                    {
                        "task_id": spec.task_id,
                        "split": "train",
                        "split_reason": "count_boundary",
                        "lineage_id": lineage_id,
                        "variant": found["recipe"].variant,
                        "goal_family": family_name,
                        "relabel": provenance["relabel"],
                        "seed": seed,
                        "intended_outcome": provenance["intended_outcome"],
                        "input_digest": bundle.input_digest,
                        "search_attempts": found["attempts"],
                        "binding_condition": found["binding"],
                    }
                )


def build_collection(
    config: dict,
    output: Path,
    assignments: dict | None = None,
    include_blind: bool = False,
) -> dict:
    """Build a collection; returns the manifest. Raises on audit findings."""
    unknown = set(config) - _REQUIRED_CONFIG_KEYS - _OPTIONAL_CONFIG_KEYS
    if unknown or not set(_REQUIRED_CONFIG_KEYS) <= set(config):
        raise ValueError(
            f"config keys must cover {sorted(_REQUIRED_CONFIG_KEYS)} plus optionals "
            f"{sorted(_OPTIONAL_CONFIG_KEYS)}, got {sorted(config)}"
        )
    fam = _FAMILIES.get(config["family"])
    if fam is None:
        raise ValueError(f"config family must be one of {sorted(_FAMILIES)}, got {config['family']!r}")
    cb = _validate_count_boundary(config.get("count_boundary"), config, fam)
    weights = config["variant_weights"]
    variants = list(weights)
    lineage_ids = [f"{fam['lineage_prefix']}{i:04d}" for i in range(int(config["n_lineages"]))]
    split_by_lineage = assign_splits(lineage_ids, int(config["split_seed"]))
    spawned = np.random.SeedSequence(int(config["master_seed"])).spawn(len(lineage_ids))
    assignments = {} if assignments is None else dict(assignments)

    output = Path(output)
    (output / "private").mkdir(parents=True, exist_ok=True)
    manifest_tasks: list[dict] = []
    default_seeds: set[int] = set()
    for lineage_id, child in zip(lineage_ids, spawned, strict=True):
        split = split_by_lineage[lineage_id]
        if split == "blind_test" and not include_blind:
            continue
        rng = np.random.default_rng(child)
        variant = str(rng.choice(variants, p=_normalize_weights(weights, variants)))
        recipe = fam["sample_recipe"](rng, variant)
        if rng.uniform() < float(config["distractor_fraction"]):
            recipe = type(recipe)(values=recipe.values | {"distractor": 1.0})
        seed = int(rng.integers(0, 2**31 - 1))
        default_seeds.add(seed)
        n_requests = int(rng.integers(1, int(config["requests_per_lineage"]) + 1))
        is_twin_lineage = rng.uniform() < float(config["twin_fraction"])
        seed_key = str(seed)
        task_ids = assignments.setdefault(seed_key, [])
        total_requests = n_requests + int(is_twin_lineage)
        while len(task_ids) < total_requests:
            task_ids.append(f"t-{secrets.token_hex(8)}")
        has_flags = recipe.variant == "supplied_flags"
        family_names = config["goal_families"].get(split)
        if not family_names:
            raise ValueError(f"config goal_families has no list for split {split!r}")
        for name in family_names:
            if name not in signals.GOAL_FAMILIES:
                raise ValueError(f"unknown goal family {name!r}")
        requests: list[tuple[AnalysisPlan, dict]] = []
        plans: list[AnalysisPlan] = []
        for _ in range(n_requests):
            plan = _sample_plan(rng, fam["resolve_public_map"](recipe), has_flags, fam)
            for _ in range(8):
                if plan not in plans:
                    break
                plan = _sample_plan(rng, fam["resolve_public_map"](recipe), has_flags, fam)
            if plan in plans:
                plan = plan.model_copy(update={"contrast": plan.contrast[::-1]})
            plans.append(plan)
            family = family_names[int(rng.integers(0, len(family_names)))]
            parameters = recipe.to_parameters() | {"goal_family": float(signals.GOAL_FAMILIES.index(family))}
            requests.append((plan, parameters))
        if is_twin_lineage:
            plan, parameters = requests[0]
            twin_recipe = type(recipe)(values=parameters | {"relabel": 1.0})
            twin_plan = plan.model_copy(update={"condition_map": dict(fam["resolve_public_map"](twin_recipe) or {})})
            requests.append((twin_plan, twin_recipe.to_parameters()))
        for request_idx, (plan, parameters) in enumerate(requests):
            spec = CaseSpec(
                seed=seed,
                lineage_id=lineage_id,
                split=split,
                task_id=task_ids[request_idx],
                family=config["family"],
                plan=plan,
                parameters=parameters,
            )
            bundle = _generate_resumable(spec, output)
            provenance = json.loads(Path(bundle.provenance_ref).read_text())
            manifest_tasks.append(
                {
                    "task_id": spec.task_id,
                    "split": split,
                    "lineage_id": lineage_id,
                    "variant": recipe.variant,
                    "goal_family": provenance["goal_family"],
                    "relabel": provenance["relabel"],
                    "seed": seed,
                    "intended_outcome": provenance["intended_outcome"],
                    "input_digest": bundle.input_digest,
                }
            )

    if cb is not None:
        _build_count_boundary(cb, config, fam, output, assignments, manifest_tasks, default_seeds)

    assignments_path = output / "private" / "assignments.json"
    assignments_path.write_text(json.dumps(assignments, indent=2, sort_keys=True) + "\n")
    split_dir = output / "trusted" / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "development"):
        ids = [t["task_id"] for t in manifest_tasks if t["split"] == name]
        (split_dir / f"{name}.json").write_text(json.dumps(sorted(ids), indent=2) + "\n")

    provenance_records = _load_provenance(output / "private" / "provenance")
    findings = find_split_contamination(provenance_records)
    findings += find_public_leaks(output / "public", output / "private" / "provenance")
    manifest = {
        "generator_version": fam["generator_version"],
        "numpy_version": np.__version__,
        "source_commit": _git_head(),
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "goal_families": config["goal_families"],
        "include_blind": include_blind,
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


def _normalize_weights(weights: dict, variants: list[str]) -> np.ndarray:
    probs = np.array([float(weights[v]) for v in variants], dtype=float)
    if (probs < 0).any() or probs.sum() <= 0:
        raise ValueError("variant_weights must be non-negative with positive total")
    return probs / probs.sum()


def _sample_plan(rng: np.random.Generator, public_map: dict | None, has_flags: bool, fam: dict) -> AnalysisPlan:
    contrast = list(fam["labels"])
    if rng.integers(0, 2):
        contrast.reverse()
    return AnalysisPlan(
        protocol_id=fam["protocol_id"],
        roi_profile=str(rng.choice(fam["roi_profiles"])),
        contrast=contrast,
        condition_map={} if public_map is None else dict(public_map),
        minimum_count=int(rng.choice(fam["minima"])),
        apply_supplied_flags=bool(rng.uniform() >= 0.3) if has_flags else True,
    )


def _generate_resumable(spec: CaseSpec, output: Path):
    """Skip tasks whose provenance already matches the spec; regenerate otherwise."""
    provenance_path = output / "private" / "provenance" / f"{spec.task_id}.json"
    spec_sha = hashlib.sha256(spec.model_dump_json().encode()).hexdigest()
    public_dir = output / "public" / spec.task_id
    verifier_path = output / "trusted" / "verifier" / f"{spec.task_id}.json"
    if provenance_path.exists():
        record = json.loads(provenance_path.read_text())
        if (
            record.get("spec_sha256") == spec_sha
            and (public_dir / "case.json").exists()
            and (public_dir / "signal.npy").exists()
            and verifier_path.exists()
            and record.get("input_digest") == hashlib.sha256((public_dir / "signal.npy").read_bytes()).hexdigest()
        ):
            return CaseBundle(
                public_dir=str(public_dir),
                verifier_ref=str(verifier_path),
                provenance_ref=str(provenance_path),
                input_digest=record["input_digest"],
            )
    return generate_case(spec, output)


def _load_provenance(directory: Path) -> list[dict]:
    if not directory.is_dir():
        return []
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, default=None)
    parser.add_argument("--include-blind", action="store_true")
    parser.add_argument("--n-lineages", type=int, default=None)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    if args.n_lineages is not None:
        config["n_lineages"] = args.n_lineages
    assignments = json.loads(args.assignments.read_text()) if args.assignments is not None else None
    manifest = build_collection(config, args.output, assignments, args.include_blind)
    sys.stdout.write(json.dumps(manifest["counts"], indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
