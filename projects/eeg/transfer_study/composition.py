"""Fully crossed alpha plan evaluation on fresh synthetic recordings with acquisition flags."""

import argparse
import json
import sys
import tempfile
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from projects.eeg.contracts.loading import load_public_case, load_signal
from projects.eeg.contracts.records import AnalysisPlan
from projects.eeg.data.alpha_transfer import _specs, _write
from projects.eeg.data.leakage import find_public_leaks
from projects.eeg.data.minimum_pairs import _git_head, _load_provenance
from projects.eeg.data.splits import find_split_contamination
from projects.eeg.evaluation.pair_transfer import REVERSAL_MARGIN_DB, load_cohort, pair_findings
from projects.eeg.generation import signals
from projects.eeg.generation.cases import generate_case
from projects.eeg.halo.bundle import build_pilot_bundle, verify_pilot_bundle
from projects.eeg.halo.freeze import freeze_development
from projects.eeg.reference.adapter import reference_result

SEED = 965132


def bits(plan: AnalysisPlan) -> tuple[bool, bool, bool, bool]:
    return (
        plan.roi_profile == "occipital2",
        plan.contrast[0] == "eyes_open",
        plan.apply_supplied_flags,
        plan.minimum_count == 20,
    )


def phrase(plan: AnalysisPlan, seconds: bool) -> str:
    occipital, _, flags, high = bits(plan)
    a, b = [s.replace("_", " ") for s in plan.contrast]
    # Both forms of reference placement and both units occur once per setting.
    # Within each recording only the two condition names are exchanged.
    request = (
        f"Taking {b} as the reference, how much higher or lower is alpha power in {a}, in dB?"
        if seconds ^ occipital ^ flags ^ high
        else f"How much higher or lower is alpha power in {a}, in dB, taking {b} as the reference?"
    )
    sites = "O1 and O2" if occipital else "O1, O2, P3 and P4"
    action = "Apply" if flags else "Ignore"
    amount = f"{2 * plan.minimum_count} seconds" if seconds else f"{plan.minimum_count} two-second windows"
    return (
        f"{request} Use only {sites}. {action} the supplied acquisition flags. "
        f"I need at least {amount} of clean EEG for each condition."
    )


def _select(rng, work, lineage, index, roi, flags, count):
    ids = ["t-" + sha256(f"{lineage}:{role}".encode()).hexdigest()[:24] for role in range(2)]
    for _ in range(100):
        recipe = signals.sample_recipe(rng, "supplied_flags")
        plan = AnalysisPlan(
            protocol_id="alpha_welch_v0",
            roi_profile=roi,
            contrast=["eyes_closed", "eyes_open"],
            condition_map=signals.resolve_public_map(recipe),
            minimum_count=count,
            apply_supplied_flags=flags,
        )
        seed = int(rng.integers(0, 2**31 - 1))
        specs = _specs(seed, recipe, plan, lineage, ids, "reversed", index)
        generate_case(specs[0], work)
        case = load_public_case(work / "public", ids[0])
        result = reference_result(case, load_signal(work / "public", case), plan)
        if case.bad_spans and result["reason"] is None and abs(result["contrast_value"]) >= REVERSAL_MARGIN_DB:
            return specs
    raise ValueError(f"No supported contrast for {lineage}")


def prepare(root):
    """Return the same values as report.prepare for this 16-recording design."""
    pilot = root / "pilot"
    frozen = root / "frozen/freeze.json"
    identity = verify_pilot_bundle(pilot, frozen)
    encoded = (pilot / "trusted/development.jsonl").read_bytes()
    manifest = json.loads((root / "data/trusted/pairs.json").read_bytes())
    public = pilot / "public"
    tasks = load_cohort(public, encoded, manifest)
    items = {r["task_id"]: r for r in map(json.loads, encoded.splitlines())}
    if Counter(bits(t["plan"]) for t in tasks.values()) != Counter(dict.fromkeys(product((False, True), repeat=4), 2)):
        raise ValueError("Incomplete factorial design")
    if len({v["recording"] for v in tasks.values()}) != 16 or len({v["prompt"] for v in items.values()}) != 32:
        raise ValueError("Unexpected recording or prompt count")
    for pair in manifest["pairs"]:
        a, b = [tasks[t] for t in pair["tasks"]]
        if pair["pair_type"] != "reversed" or a["recording"] != b["recording"] or pair_findings((a, b), "reversed"):
            raise ValueError("Invalid reversal pair")
    return public, identity, json.loads(frozen.read_bytes()), encoded, items, tasks, manifest["pairs"]


def build(root: Path, seed: int = SEED):
    root.mkdir(mode=0o700, parents=True)
    data, frozen, pilot = (root / key for key in ("data", "frozen", "pilot"))
    rng = np.random.default_rng(seed)
    pairs, tasks = [], []
    design = product(("occipital2", "posterior4"), (False, True), (10, 20), (False, True))
    with tempfile.TemporaryDirectory() as work:
        for index, (roi, flags, count, seconds) in enumerate(design):
            lineage = f"composition-{seed}-{index:02d}"
            specs = _select(rng, Path(work), lineage, index, roi, flags, count)
            pairs.append({"lineage": lineage, "pair_type": "reversed", "tasks": [s.task_id for s in specs]})
            for spec in specs:
                bundle = generate_case(spec, data)
                case_path = data / "public" / spec.task_id / "case.json"
                case = json.loads(case_path.read_bytes())
                case["goal"] = phrase(spec.plan, seconds)
                _write(case_path, case)
                path = Path(bundle.provenance_ref)
                row = json.loads(path.read_bytes())
                row["composition"] = {"goal": case["goal"], "seconds": seconds}
                _write(path, row)
                tasks.append(
                    {
                        "task_id": spec.task_id,
                        "lineage_id": lineage,
                        "split": "development",
                        "variant": row["variant"],
                        "seed": spec.seed,
                        "input_digest": bundle.input_digest,
                        "intended_outcome": row["intended_outcome"],
                    }
                )
    provenance = data / "private/provenance"
    if issues := find_split_contamination(_load_provenance(provenance)) + find_public_leaks(
        data / "public", provenance
    ):
        raise ValueError(issues)
    pair_path = data / "trusted/pairs.json"
    _write(pair_path, {"pairs": pairs})
    _write(data / "trusted/splits/development.json", sorted(t["task_id"] for t in tasks))
    _write(data / "trusted/splits/train.json", [])
    _write(
        data / "private/manifest.json",
        {
            "source_commit": _git_head(),
            "numpy_version": np.__version__,
            "include_blind": False,
            "audit_findings": [],
            "counts": {"by_split": {"development": 32}, "by_pair_type": {"reversed": 16}},
            "tasks": tasks,
        },
    )
    freeze_development(data, frozen, minimum_cases=32, contract_version="v4")
    build_pilot_bundle(data, frozen, pilot)
    _, identity, _, _, _, refs, _ = prepare(root)
    parity = {task_id: sum(bits(t["plan"])) % 2 for task_id, t in refs.items()}
    _write(root / "parity.json", parity)
    lock = {
        "seed": seed,
        "identity": identity,
        "pairs_sha256": sha256(pair_path.read_bytes()).hexdigest(),
        "parity_sha256": sha256((root / "parity.json").read_bytes()).hexdigest(),
        "generator_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    _write(root / "composition.json", lock)
    return lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    opts = parser.parse_args()
    sys.stdout.write(json.dumps(build(opts.root, opts.seed), indent=2) + "\n")
