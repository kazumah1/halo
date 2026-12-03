"""Lineage-level split assignment and cross-split contamination checks."""

import hashlib
from collections.abc import Iterable, Mapping
from typing import Any

SPLIT_NAMES = ("train", "development", "blind_test")


def assign_splits(lineage_ids: list[str] | tuple[str, ...], seed: int) -> dict[str, str]:
    """Hash each lineage ID to a stable split: <0.70 train, <0.85 development, else blind_test."""
    if len(set(lineage_ids)) != len(lineage_ids):
        raise ValueError("duplicate lineage IDs are not allowed")
    assignments = {}
    for lineage in lineage_ids:
        digest = hashlib.sha256(f"{seed}:{lineage}".encode()).digest()
        draw = int.from_bytes(digest[:8], "big") / 2**64
        assignments[lineage] = SPLIT_NAMES[0] if draw < 0.70 else SPLIT_NAMES[1] if draw < 0.85 else SPLIT_NAMES[2]
    return assignments


def find_split_contamination(records: Iterable[Mapping[str, Any]]) -> list[str]:
    """Report lineage/digest/seed/task/fingerprint collisions across splits.

    Each record needs task_id, lineage_id, split, seed, input_digest and
    signal_fingerprint (the scale/sign-invariant hash stored in provenance).
    """
    findings: list[str] = []
    rows = list(records)
    lineage_splits: dict[str, set] = {}
    digest_lineages: dict[str, set] = {}
    seed_lineages: dict[int, set] = {}
    fingerprint_rows: dict[str, list] = {}
    task_ids: set = set()
    for row in rows:
        for key in ("task_id", "lineage_id", "split", "seed", "input_digest"):
            if key not in row:
                raise ValueError(f"contamination record missing {key!r}")
        lineage_splits.setdefault(row["lineage_id"], set()).add(row["split"])
        if row["task_id"] in task_ids:
            findings.append(f"duplicate task_id {row['task_id']}")
        task_ids.add(row["task_id"])
        digest_lineages.setdefault(row["input_digest"], set()).add(row["lineage_id"])
        seed_lineages.setdefault(int(row["seed"]), set()).add(row["lineage_id"])
        fingerprint_rows.setdefault(row.get("signal_fingerprint"), []).append(
            (row["task_id"], row["lineage_id"], row["split"])
        )
    for lineage, splits in lineage_splits.items():
        if len(splits) > 1:
            findings.append(f"lineage {lineage} assigned to multiple splits {sorted(splits)}")
    for digest, lineages in digest_lineages.items():
        splits_of = {s for line in lineages for s in lineage_splits.get(line, ())}
        if len(splits_of) > 1:
            findings.append(f"input_digest {digest[:16]}… shared across splits {sorted(splits_of)}")
    for seed, lineages in seed_lineages.items():
        splits_of = {s for line in lineages for s in lineage_splits.get(line, ())}
        if len(lineages) > 1 or len(splits_of) > 1:
            findings.append(f"seed {seed} reused across lineages/splits {sorted(splits_of)}")
    for fingerprint, hits in fingerprint_rows.items():
        if fingerprint is None:
            continue
        splits_of = {split for _, _, split in hits}
        if len(splits_of) > 1:
            tasks = [task for task, _, _ in hits]
            findings.append(f"signal fingerprint collision across splits for tasks {sorted(tasks)}")
    return findings
