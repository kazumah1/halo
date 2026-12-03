"""Independent leakage and split audit of a generated EEG collection directory.

Reads public/, private/provenance/ and trusted/splits/ only; shares no code with the generator's own checks.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.signal

from projects.eeg.contracts.loading import load_public_case, load_signal
from projects.eeg.contracts.records import PublicCase

SLOT_WORDS = re.compile(r"\b(posterior|occipital|eyes-open|eyes-closed)\b")
NOISE_BAND_HZ = (70.0, 110.0)
NOISE_EDGE_SAMPLES = 1000
NOISE_FLOOR_V = 0.05e-6
REUSED_NOISE_CORRELATION = 0.5


@dataclass(frozen=True)
class CollectionRow:
    task_id: str
    split: str
    case: PublicCase
    provenance: dict


def load_collection(root: Path) -> list[CollectionRow]:
    rows = []
    for split_file in sorted((root / "trusted" / "splits").glob("*.json")):
        for task_id in json.loads(split_file.read_text()):
            provenance = json.loads((root / "private" / "provenance" / f"{task_id}.json").read_text())
            rows.append(
                CollectionRow(task_id, split_file.stem, load_public_case(root / "public", task_id), provenance)
            )
    return rows


def _private_tokens(provenance: dict) -> dict[str, str]:
    spec = provenance["case_spec"]
    tokens = {
        "seed": str(spec["seed"]),
        "lineage_id": spec["lineage_id"],
        "split": f'"{spec["split"]}"',
        "generator_version": provenance["generator_version"],
        "defect_kind": f'"{provenance["injected_defects"]["kind"]}"',
    }
    for name, value in spec["parameters"].items():
        if not float(value).is_integer() and abs(value) >= 1e-3:
            tokens[f"parameter:{name}"] = f"{value:.6g}"
    return tokens


def find_private_tokens(root: Path, rows: list[CollectionRow]) -> list[tuple[str, str]]:
    """(task_id, token name) for every private value found in a public file name or public file text."""
    hits = []
    for row in rows:
        directory = root / "public" / row.task_id
        public_text = "".join(
            p.name + (p.read_text() if p.suffix == ".json" else p.read_bytes()[:256].decode("latin1"))
            for p in sorted(directory.iterdir())
        )
        hits += [
            (row.task_id, name) for name, token in _private_tokens(row.provenance).items() if token in public_text
        ]
    return hits


def find_split_crossings(rows: list[CollectionRow]) -> dict[str, list[str]]:
    """Lineages and signal digests that appear in more than one split."""
    by_key: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        by_key[f"lineage:{row.provenance['case_spec']['lineage_id']}"].add(row.split)
        by_key[f"signal:{row.case.input_digest}"].add(row.split)
    return {key: sorted(splits) for key, splits in sorted(by_key.items()) if len(splits) > 1}


def resolve_goal_template(goal: str) -> str:
    """The goal's first sentence with ROI and condition words masked: its phrasing family."""
    return SLOT_WORDS.sub("<slot>", goal.split(". ")[0].rstrip("."))


def count_goal_templates(rows: list[CollectionRow]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        counts[row.split][resolve_goal_template(row.case.goal)] += 1
    return {split: dict(c) for split, c in sorted(counts.items())}


def _noise_trace(root: Path, case: PublicCase) -> np.ndarray:
    signal = np.nan_to_num(np.asarray(load_signal(root / "public", case)[0], dtype=np.float64))
    b, a = scipy.signal.butter(4, NOISE_BAND_HZ, btype="band", fs=case.sampling_rate)
    trace = scipy.signal.filtfilt(b, a, signal)[NOISE_EDGE_SAMPLES:-NOISE_EDGE_SAMPLES]
    # Clip at 5 robust SDs so an injected spike or a NaN step cannot dominate the correlation.
    limit = 5 * 1.4826 * np.median(np.abs(trace - np.median(trace)))
    return np.clip(trace, -limit, limit)


def find_reused_noise(root: Path, rows: list[CollectionRow]) -> list[tuple[str, str, float]]:
    """Pairs of distinct signals whose first-channel noise above the alpha and line bands correlates.

    Reused noise correlates along the whole recording, so traces are compared over their full common
    length: a filter's response to a step that happens to align in two recordings is diluted, not counted.
    """
    first = {}
    for row in rows:
        first.setdefault(row.case.input_digest, row)
    digests = list(first)
    raw = [_noise_trace(root, first[d].case) for d in digests]
    length = min(len(t) for t in raw)
    traces = np.stack([t[:length] - t[:length].mean() for t in raw])
    norms = np.linalg.norm(traces, axis=1, keepdims=True)
    silent = norms[:, 0] < NOISE_FLOOR_V * np.sqrt(length)
    traces = np.where(silent[:, None], 0.0, traces / np.where(norms > 0, norms, 1.0))
    corr = np.abs(traces @ traces.T)
    pairs = zip(*np.nonzero(np.triu(corr, k=1) > REUSED_NOISE_CORRELATION), strict=True)
    return [(first[digests[i]].task_id, first[digests[j]].task_id, float(corr[i, j])) for i, j in pairs]


def build_report(root: Path) -> dict:
    rows = load_collection(root)
    templates = count_goal_templates(rows)
    train_templates = set(templates.get("train", {}))
    return {
        "tasks": len(rows),
        "tasks_per_split": dict(Counter(row.split for row in rows)),
        "private_tokens_in_public": find_private_tokens(root, rows),
        "split_crossings": find_split_crossings(rows),
        "goal_templates": templates,
        "held_out_goal_templates": {
            split: sorted(set(counts) - train_templates) for split, counts in templates.items() if split != "train"
        },
        "reused_noise_pairs": find_reused_noise(root, rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        json.dump(build_report(args.collection), stream, indent=2)
        stream.write("\n")
