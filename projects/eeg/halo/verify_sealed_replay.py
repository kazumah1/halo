"""Classify a completed clean-node replay against the original sealed aggregate."""

import argparse
import json
import math
import re
import sys
from hashlib import sha256
from pathlib import Path

SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def read_json(path: Path) -> tuple[dict, str]:
    payload = path.read_bytes()
    return json.loads(payload), sha256(payload).hexdigest()


def metric_changes(original, replay, path=""):
    """Yield differences between leaves of two aggregate metric trees."""
    if isinstance(original, dict) and isinstance(replay, dict) and original.keys() == replay.keys():
        for key in sorted(original):
            yield from metric_changes(original[key], replay[key], f"{path}/{key}")
    elif isinstance(original, list) and isinstance(replay, list) and len(original) == len(replay):
        for index, (before, after) in enumerate(zip(original, replay, strict=True)):
            yield from metric_changes(before, after, f"{path}/{index}")
    elif type(original) in (float, int) and type(replay) is type(original):
        if original != replay:
            yield {"metric": path, "original": original, "replay": replay, "difference": replay - original}
    elif original is None or replay is None:
        if original != replay:
            yield {"metric": path, "original": original, "replay": replay, "difference": None}
    else:
        raise ValueError(f"Unexpected metric structure at {path}")


def verify(original_path: Path, protocol_path: Path, scratch: Path) -> dict:
    original, original_digest = read_json(original_path)
    protocol, protocol_digest = read_json(protocol_path)
    replay, replay_digest = read_json(scratch / "report.json")
    receipt, receipt_digest = read_json(scratch / "replay-execution.json")
    if (
        original.get("protocol_sha256") != protocol["source_protocol_sha256"]
        or replay.get("protocol_sha256") != protocol_digest
        or receipt["protocol_sha256"] != protocol_digest
        or receipt["report_sha256"] != replay_digest
        or receipt["evaluator_image"] != protocol["evaluator_image"]
        or receipt["server_image"] != protocol["server_argv"][protocol["server_argv"].index("--") - 1]
        or not math.isfinite(receipt["wall_seconds"])
        or receipt["wall_seconds"] <= 0
    ):
        raise ValueError("Replay report or execution receipt does not match the two protocol identities")
    for key in ("cohort", "sealed_isolation_sha256", "split", "samples_per_case"):
        if original[key] != replay[key]:
            raise ValueError(f"Replay changed the locked {key}")

    per_seed = {}
    for before, after, planned in zip(
        original["repetitions"], replay["repetitions"], protocol["repetitions"], strict=True
    ):
        for key in ("training_seed", "sampling_seed", "checkpoint"):
            if before[key] != after[key]:
                raise ValueError(f"Replay changed a repetition's {key}")
        seed = planned["training_seed"]
        if (
            after["training_seed"] != seed
            or after["sampling_seed"] != planned["sampling_seed"]
            or after["checkpoint"]["checkpoint_receipt_sha256"] != planned["receipt_sha256"]
            or seed in per_seed
        ):
            raise ValueError("Replay repetitions do not match the locked seeds and receipts")
        for arm in ("base", "trained"):
            digests = after["archive_sha256"][arm]
            if any(not SHA256_PATTERN.fullmatch(digests[key]) for key in ("results_sha256", "trajectories_sha256")):
                raise ValueError("Replay is missing a native archive digest")
        per_seed[seed] = list(metric_changes(before["all"], after["all"], f"/repetitions/{seed}/all"))
    if len(per_seed) != 3:
        raise ValueError("Replay must cover three locked repetitions")

    pooled = []
    for key in ("groups", "primary", "without_nudge"):
        pooled.extend(metric_changes(original[key], replay[key], f"/{key}"))
    return {
        "classification": "replication_with_differences" if pooled or any(per_seed.values()) else "exact_metrics",
        "original_report_sha256": original_digest,
        "replay_report_sha256": replay_digest,
        "execution_receipt_sha256": receipt_digest,
        "pooled_metric_changes": pooled,
        "per_seed_metric_changes": per_seed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    args = parser.parse_args()
    json.dump(verify(args.original, args.protocol, args.scratch), sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
