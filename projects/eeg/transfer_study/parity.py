"""Split the frozen plan demonstrations by the parity of four binary protocol choices."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random

SOURCE_MANIFEST = "09a0053d07694c2d702fb9fc5b662181157467cf43057f3f310d2b4829858ed9"
ROIS = ("posterior4", "occipital2")
DIRECTIONS = (["eyes_closed", "eyes_open"], ["eyes_open", "eyes_closed"])
UNITS = ("windows", "seconds")


def setting(plan: dict) -> int:
    """Encode ROI, numerator, flag policy and normalized minimum as bits, in that order."""
    if ("minimum_count" in plan) == ("minimum" in plan):
        raise ValueError("Expected exactly one minimum")
    if "minimum" in plan:
        minimum = plan["minimum"]
        amount = minimum["amount"]
        unit = minimum["unit"]
        if unit not in UNITS or type(amount) is not int or (unit == "seconds" and amount % 2):
            raise ValueError("Invalid minimum amount or unit")
        count = amount // 2 if unit == "seconds" else amount
    else:
        count = plan["minimum_count"]
    flags = plan["apply_supplied_flags"]
    if type(count) is not int or count not in (10, 20) or type(flags) is not bool:
        raise ValueError("Outside the binary protocol panel")
    roi = ROIS.index(plan["roi_profile"])
    first = DIRECTIONS.index(list(plan["contrast"]))
    return 8 * roi + 4 * first + 2 * flags + int(count == 20)


def fold(plan: dict) -> int:
    return setting(plan).bit_count() % 2


def settings():
    """Replay the initial plan_train.generate shuffle, including cases which stop before commitment."""
    items = list(product(range(16), UNITS)) * 4 + [(i, "windows") for i in range(16)]
    Random(41235).shuffle(items)
    return items


def _check(row, entry, i, code, unit):
    task = "t-" + sha256(f"plan-sft-v1:{i}".encode()).hexdigest()[:24]
    if entry["task_id"] != task or entry["lineage_id"] != f"plan-train-v1-{i:03}" or entry["split"] != "train":
        raise ValueError("Unexpected provenance")
    if row["messages"][1]["content"] != entry["goal"] + "\nRecording handle: rec-" + task:
        raise ValueError("Request differs from provenance")
    calls = {
        fn["name"]: json.loads(fn["arguments"])
        for msg in row["messages"]
        for call in msg.get("tool_calls", [])
        for fn in [call["function"]]
    }
    qc = calls["summarize_qc"]
    if qc["roi_profile"] != ROIS[code >> 3] or qc["apply_supplied_flags"] is not bool(code & 2):
        raise ValueError("Wrong QC request")
    if "commit_plan" not in calls:
        if calls["submit_result"]["submission"]["status"] != "abstain":
            raise ValueError("Missing plan")
        return False
    plan = calls["commit_plan"]["plan"]
    if setting(plan) != code or plan["minimum"]["unit"] != unit:
        raise ValueError("Wrong committed plan")
    return True


def split(source: Path, output: Path, validation_lineages: int = 8) -> None:
    manifest = (source / "manifest.json").read_bytes()
    if sha256(manifest).hexdigest() != SOURCE_MANIFEST:
        raise ValueError("Expected the original plan_train export")
    info = json.loads(manifest)
    data = (source / "train.jsonl").read_bytes()
    if sha256(data).hexdigest() != info["rows"]["train"]["sha256"] or (source / "test.jsonl").read_bytes():
        raise ValueError("Export differs from the original")
    groups = ([], [])
    for i, (line, entry, (code, unit)) in enumerate(
        zip(data.splitlines(keepends=True), info["provenance"], settings(), strict=True)
    ):
        committed = _check(json.loads(line), entry, i, code, unit)
        groups[code.bit_count() % 2].append((line, entry, code, unit, committed))
    if not 0 < validation_lineages < 72:
        raise ValueError("Invalid validation size")
    for index, rows in enumerate(groups):
        # Match sft_preflight.build_sft_dataset without loading the model or tokenizer.
        ids = [entry["lineage_id"] for _, entry, *_ in rows]
        ranked = sorted(ids, key=lambda key: (sha256(f"halo-eeg-sft:{key}".encode()).digest(), key))
        validation = set(ranked[:validation_lineages])
        train = [row for row in rows if row[1]["lineage_id"] not in validation]
        expected = {code for code in range(16) if code.bit_count() % 2 == index}
        counts = Counter(f"{code:04b}-{unit}" for _, _, code, unit, _ in train)
        plans = Counter(f"{code:04b}" for _, _, code, _, committed in train if committed)
        if len(rows) != 72 or len(counts) != 16 or set(plans) != {f"{code:04b}" for code in expected}:
            raise ValueError("Missing training configuration after splitting validation")
        payload = b"".join(row[0] for row in rows)
        result = {
            "contract_sha256": info["contract_sha256"],
            "rows": {
                "train": {"count": len(rows), "sha256": sha256(payload).hexdigest()},
                "test": info["rows"]["test"],
            },
            "provenance": [row[1] for row in rows],
        }
        audit = {
            "source_manifest_sha256": SOURCE_MANIFEST,
            "fold": index,
            "train_rows": len(train),
            "validation_lineage_ids": sorted(validation),
            "train_requests": counts,
            "train_committed_plans": plans,
        }
        folder = output / str(index) / "export"
        folder.mkdir(parents=True)
        (folder / "train.jsonl").write_bytes(payload)
        (folder / "test.jsonl").write_bytes(b"")
        (folder / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
        (folder.parent / "coverage.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--validation-lineages", type=int, default=8)
    args = parser.parse_args()
    split(args.source, args.output, args.validation_lineages)
