"""Build the fresh, development-only alpha transfer cohort and its trusted pair manifest."""

import argparse
import hmac
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from projects.eeg.contracts.loading import load_public_case, load_signal
from projects.eeg.contracts.records import AnalysisPlan, CaseSpec, PublicCase
from projects.eeg.data.collection import _FAMILIES, _cb_search
from projects.eeg.data.leakage import find_public_leaks
from projects.eeg.data.minimum_pairs import _git_head, _load_provenance
from projects.eeg.data.splits import find_split_contamination
from projects.eeg.evaluation.export_isolation import normalize_goal
from projects.eeg.evaluation.pair_transfer import PAIR_TYPES, REVERSAL_MARGIN_DB
from projects.eeg.generation import signals
from projects.eeg.generation.cases import build_goal, generate_case
from projects.eeg.reference.adapter import reference_result

FAMILY = "alpha_compare"
GOAL_STYLES = ("question", "channel_explicit", "ratio_wording")
ISOLATION_FIELDS = ("task_id", "lineage_id", "seed", "input_digest", "signal_fingerprint")


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _derive(key: bytes, label: str) -> bytes:
    return hmac.digest(key, f"alpha-transfer-development-v1:{label}".encode(), "sha256")


def _exclusion_index(collections: list[Path]) -> tuple[dict, set[str]]:
    excluded = {field: set() for field in ISOLATION_FIELDS}
    goals = set()
    for root in collections:
        manifest = json.loads((root / "private/manifest.json").read_bytes())
        if manifest["include_blind"]:
            raise ValueError("use non-blind collections in the development generator")
        rows = _load_provenance(root / "private/provenance")
        if {row["task_id"] for row in rows} != {row["task_id"] for row in manifest["tasks"]}:
            raise ValueError("exclusion provenance differs from its collection manifest")
        for row in rows:
            case = PublicCase.model_validate_json((root / "public" / row["task_id"] / "case.json").read_bytes())
            goals.add(normalize_goal(case.goal))
            for field in excluded:
                excluded[field].add(row[field])
    return excluded, goals


def _ordinary_candidate(rng, index):
    variant = ("clean", "artifact_windows", "supplied_flags")[index % 3]
    recipe = signals.sample_recipe(rng, variant)
    order = list(signals.SEMANTIC_LABELS)
    if index % 2:
        order.reverse()
    code_map = signals.resolve_public_map(recipe)
    plan = AnalysisPlan(
        protocol_id="alpha_welch_v0",
        roi_profile=("posterior4", "occipital2")[(index // 2) % 2],
        contrast=order,
        condition_map=code_map,
        minimum_count=(10, 20)[(index // 3) % 2],
        apply_supplied_flags=bool((index // 2) % 2),
    )
    return int(rng.integers(0, 2**31 - 1)), recipe, plan


def _specs(seed, recipe, plan, lineage, ids, pair_type, index):
    if pair_type == "invariant":
        plans = (plan, plan)
        styles = (
            ("question", "channel_explicit"),
            ("channel_explicit", "ratio_wording"),
            ("ratio_wording", "question"),
        )[index % 3]
    else:
        field = {"contrast": plan.contrast[::-1]} if pair_type == "reversed" else {"minimum_count": 20}
        plans = (plan, plan.model_copy(update=field))
        styles = (GOAL_STYLES[index % len(GOAL_STYLES)],) * 2
    specs = []
    for task_id, task_plan, style in zip(ids, plans, styles, strict=True):
        parameters = recipe.to_parameters() | {"goal_family": float(signals.GOAL_FAMILIES.index(style))}
        if pair_type != "invariant":
            parameters["pair_phrasing"] = 1.0
        specs.append(
            CaseSpec(
                seed=seed,
                lineage_id=lineage,
                split="development",
                task_id=task_id,
                family=FAMILY,
                plan=task_plan,
                parameters=parameters,
            )
        )
    return specs


def _choose_pair(key, pair_type, index, excluded, excluded_goals, work):
    lineage = f"alpha-transfer-dev-{pair_type}-{index + 1:02d}"
    ids = [f"t-{_derive(key, f'{lineage}:{role}').hex()[:24]}" for role in ("first", "second")]
    if lineage in excluded["lineage_id"] or set(ids) & excluded["task_id"]:
        raise ValueError("cohort key repeats an evaluator task identity")
    rng = np.random.default_rng(int.from_bytes(_derive(key, lineage)[:16], "big"))
    for _ in range(100):
        if pair_type == "count_threshold":
            candidate = _cb_search(rng, _FAMILIES[FAMILY], 12 + index % 8, "", 2000, work, lineage)
            seed, recipe, plan = candidate["seed"], candidate["recipe"], candidate["plan"]
        else:
            seed, recipe, plan = _ordinary_candidate(rng, index)
        if seed in excluded["seed"]:
            continue
        specs = _specs(seed, recipe, plan, lineage, ids, pair_type, index)
        probe = generate_case(specs[0], work)
        case = load_public_case(work / "public", specs[0].task_id)
        row = json.loads(Path(probe.provenance_ref).read_bytes())
        if (
            probe.input_digest in excluded["input_digest"]
            or row["signal_fingerprint"] in excluded["signal_fingerprint"]
        ):
            continue
        signal = load_signal(work / "public", case)
        result = reference_result(case, signal, plan)
        if result["reason"] is not None or (
            pair_type == "reversed" and abs(result["contrast_value"]) < REVERSAL_MARGIN_DB
        ):
            continue
        goals = {
            normalize_goal(
                build_goal(
                    spec,
                    signals.SpectralRecipe.from_parameters(spec.parameters),
                    bool(case.bad_channels or case.bad_spans),
                )
            )
            for spec in specs
        }
        if len(goals) != 2 or goals & excluded_goals:
            continue
        return specs
    raise RuntimeError(f"pair search exhausted its candidates for {lineage}")


def build_development(key: bytes, output: Path, *, per_type: int, against: list[Path]) -> dict:
    """Create two tasks per independent lineage under the v4 development contract."""
    if len(key) != 32 or not 1 <= per_type <= 8:
        raise ValueError("provide a 32-byte private key and between 1 and 8 lineages per pair type")
    commit = _git_head()
    if commit is None:
        raise ValueError("run generation from a Git checkout")
    output.mkdir(mode=0o700)
    excluded, goals = _exclusion_index(against)
    pairs, tasks = [], []
    with tempfile.TemporaryDirectory(prefix="halo-transfer-search-") as tmp:
        work = Path(tmp)
        for pair_type in PAIR_TYPES:
            for index in range(per_type):
                specs = _choose_pair(key, pair_type, index, excluded, goals, work)
                pairs.append(
                    {"lineage": specs[0].lineage_id, "pair_type": pair_type, "tasks": [s.task_id for s in specs]}
                )
                pair_digests = set()
                for spec in specs:
                    bundle = generate_case(spec, output)
                    provenance = json.loads(Path(bundle.provenance_ref).read_bytes())
                    case = load_public_case(output / "public", spec.task_id)
                    pair_digests.add(bundle.input_digest)
                    goals.add(normalize_goal(case.goal))
                    tasks.append(
                        {
                            "task_id": spec.task_id,
                            "lineage_id": spec.lineage_id,
                            "split": "development",
                            "variant": provenance["variant"],
                            "seed": spec.seed,
                            "input_digest": bundle.input_digest,
                            "intended_outcome": provenance["intended_outcome"],
                        }
                    )
                    for field, value in (
                        ("task_id", spec.task_id),
                        ("lineage_id", spec.lineage_id),
                        ("seed", spec.seed),
                        ("input_digest", bundle.input_digest),
                        ("signal_fingerprint", provenance["signal_fingerprint"]),
                    ):
                        excluded[field].add(value)
                if len(pair_digests) != 1:
                    raise RuntimeError("pair members did not reproduce the same signal")
    provenance_rows = _load_provenance(output / "private/provenance")
    findings = find_split_contamination(provenance_rows)
    findings += find_public_leaks(output / "public", output / "private/provenance")
    if findings:
        raise ValueError(f"cohort leakage checks found {len(findings)} issues")
    _write(output / "trusted/pairs.json", {"pairs": pairs})
    _write(output / "trusted/splits/development.json", sorted(row["task_id"] for row in tasks))
    _write(output / "trusted/splits/train.json", [])
    manifest = {
        "source_commit": commit,
        "numpy_version": np.__version__,
        "include_blind": False,
        "audit_findings": [],
        "counts": {
            "by_split": {"development": len(tasks)},
            "by_pair_type": dict(Counter(p["pair_type"] for p in pairs)),
        },
        "tasks": tasks,
    }
    _write(output / "private/manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file", required=True, type=Path, help="Private file containing 32 bytes as hex")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--against", action="append", type=Path, default=[], help="Existing non-blind collection")
    parser.add_argument("--lineages-per-type", type=int, default=8)
    args = parser.parse_args()
    report = build_development(
        bytes.fromhex(args.key_file.read_text()), args.output, per_type=args.lineages_per_type, against=args.against
    )
    sys.stdout.write(json.dumps(report["counts"]) + "\n")


if __name__ == "__main__":
    main()
