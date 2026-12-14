"""Make or locally check the MPI-LEMON supplement, independent of the main judge kit."""

import argparse
import gzip
import io
import json
import re
import sys
import tarfile
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

from projects.eeg.halo.bundle import verify_pilot_bundle
from projects.eeg.transfer_study import judge, replay, report
from projects.eeg.transfer_study.lemon_source import SUBJECTS
from projects.eeg.transfer_study.receipts import CANDIDATE, ORIGINAL

FREEZE = "5090b7c85c941fb47b33fddb4df721e8f0c6a10ce2a3b7536b0280da0290f07b"
PANEL = Path("cohorts/lemon")
ARCHIVES = Path("archives/lemon")


def _entries(root: Path, archives: Path, isolation: Path):
    """Allow only frozen derived signals, reference files and the nine checklist archives."""
    spec = report.read(isolation)
    replay.verify_panel(root, spec)
    identity = verify_pilot_bundle(root / "pilot", root / "frozen/freeze.json")
    if identity != spec["identity"] or identity["freeze_sha256"] != FREEZE or any(spec["overlaps"].values()):
        raise ValueError("Expected the isolated MPI-LEMON freeze")
    freeze = report.read(root / "frozen/freeze.json")
    dataset = (root / "pilot/trusted/development.jsonl").read_bytes()
    yield PANEL / "isolation.json", isolation
    for name in ("data/trusted/pairs.json", "frozen/freeze.json", "sensitivity.json"):
        yield PANEL / name, root / name
    for name in ("freeze.json", "evaluation.yaml", "development.jsonl"):
        yield PANEL / "pilot/trusted" / name, root / "pilot/trusted" / name
    for entry in freeze["inputs"]:
        for name in ("case.json", "signal.npy"):
            suffix = Path("pilot/public") / entry["task_id"] / name
            yield PANEL / suffix, root / suffix
    settings = None
    for seed in report.SEEDS:
        for model in ("base", "original", "candidate"):
            arm = "checklist" if model == "base" else "trained_checklist"
            receipt = CANDIDATE if model == "candidate" else ORIGINAL
            folder = Path(str(seed)) / model
            meta, _, _ = report.validate_arm(archives / folder, arm, seed, receipt, identity, freeze, dataset)
            if settings is not None and settings != meta:
                raise ValueError("Inconsistent rollout settings")
            settings = meta
            for suffix in ("results.json", "trajectories.jsonl", "score.json"):
                path = folder / f"{arm}-{suffix}"
                yield ARCHIVES / path, archives / path


def _content(name: Path, source: Path):
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"Unexpected packet source for {name}")
    raw = source.read_bytes()
    if name == PANEL / "sensitivity.json":
        # Use the same anonymous lineage keys as pairs.json. Exclude archive subject codes.
        rows = json.loads(raw)
        for i, (row, subject) in enumerate(zip(rows, SUBJECTS, strict=True), 1):
            if "subject" in row:
                if row.pop("subject") != subject or "lineage" in row:
                    raise ValueError("Unexpected sensitivity participant order")
                row["lineage"] = f"lemon-{i:03d}"
            if set(row) != {"lineage", "roi", "minimum", "native", "converted"} or row["lineage"] != f"lemon-{i:03d}":
                raise ValueError("Unexpected sensitivity record")
        raw = (json.dumps(rows, indent=2, allow_nan=False) + "\n").encode()
    if name.suffix != ".npy" and re.search(
        rb"hf_[A-Za-z0-9]{20,}|Bearer |\.hf\.jobs|/Users/|/private/tmp/|sub-01\d{4}", raw
    ):
        raise ValueError(f"Review private metadata in {name}")
    return raw


def pack(root: Path, archives: Path, isolation: Path, output: Path) -> str:
    entries = list(_entries(root, archives, isolation))
    with NamedTemporaryFile(dir=output.parent) as target:
        with (
            gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0) as zipped,
            tarfile.open(mode="w", fileobj=zipped, format=tarfile.USTAR_FORMAT) as packet,
        ):
            for name, source in entries:
                data = _content(name, source)
                item = tarfile.TarInfo(name.as_posix())
                item.size, item.mode = len(data), 0o600
                packet.addfile(item, io.BytesIO(data))
        target.seek(0)
        digest = file_digest(target, "sha256").hexdigest()
        output.hardlink_to(target.name)
        return digest


def unpack(local: Path, kit: Path, expected: str) -> None:
    """Verify the caller's independent digest first, then check integrity without replaying tools."""
    kit.mkdir(mode=0o700)
    judge._unpack(kit, local, "lemon", expected=expected)
    root = kit / PANEL
    entries = list(_entries(root, kit / ARCHIVES, root / "isolation.json"))
    if {name for name, _ in entries} != {p.relative_to(kit) for p in kit.rglob("*") if p.is_file()}:
        raise ValueError("Unexpected contents of the lemon supplement")
    for name, source in entries:
        _content(name, source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    build = commands.add_parser("pack")
    for name in ("root", "archives", "isolation", "output"):
        build.add_argument("--" + name, type=Path, required=True)
    check = commands.add_parser("unpack")
    check.add_argument("--local", type=Path, required=True)
    check.add_argument("--kit", type=Path, required=True)
    check.add_argument("--expected", required=True)
    args = parser.parse_args()
    if args.mode == "pack":
        digest = pack(args.root, args.archives, args.isolation, args.output)
        sys.stdout.write(f"{digest}  {args.output.name}\n")
    else:
        unpack(args.local, args.kit, args.expected)


if __name__ == "__main__":
    main()
