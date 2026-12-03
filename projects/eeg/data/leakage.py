"""Public/private separation audit for generated EEG cases."""

import hashlib
import json
import os
from pathlib import Path

from projects.eeg.contracts.records import PublicCase

_ALLOWED_FILES = {"case.json", "signal.npy"}
_FORBIDDEN_SUBSTRINGS = ("private", "trusted", "provenance")


def find_public_leaks(public_root: Path, provenance_root: Path) -> list[str]:
    """Audit public_root against provenance: only case.json+signal.npy per task dir,
    no seed/variant/recipe/latent/path disclosure, flags equal supplied flags."""
    findings: list[str] = []
    public_root = Path(public_root)
    provenance_root = Path(provenance_root)
    if not public_root.is_dir():
        return [f"public root {public_root} does not exist"]
    for entry in sorted(public_root.rglob("*")):
        if entry.is_symlink():
            findings.append(f"symlink in public root: {entry}")
            continue
        if entry.is_dir():
            continue
        rel = entry.relative_to(public_root)
        if len(rel.parts) != 2 or rel.name not in _ALLOWED_FILES:
            findings.append(f"unexpected file in public root: {rel}")
    for task_dir in sorted(p for p in public_root.iterdir() if p.is_dir()):
        task_id = task_dir.name
        case_path = task_dir / "case.json"
        provenance_path = provenance_root / f"{task_id}.json"
        provenance = json.loads(provenance_path.read_text()) if provenance_path.exists() else None
        if provenance is None:
            findings.append(f"{task_id}: no provenance record to compare against")
        try:
            case = PublicCase.model_validate_json(case_path.read_bytes())
        except Exception as exc:
            findings.append(f"{task_id}: case.json fails validation: {exc}")
            continue
        if case.task_id != task_id:
            findings.append(f"{task_id}: directory name differs from case task_id")
        _check_signal_header(task_dir / "signal.npy", task_id, findings)
        texts = {"case.json": case_path.read_text()}
        findings += _check_text(task_id, case, texts, provenance)
    return findings


def _check_signal_header(path: Path, task_id: str, findings: list[str]) -> None:
    if not path.exists():
        findings.append(f"{task_id}: signal.npy missing")
        return
    raw = path.read_bytes()
    if not raw.startswith(b"\x93NUMPY"):
        findings.append(f"{task_id}: signal.npy is not an NPY file")
        return
    major = raw[6]
    if major == 1:
        hlen = int.from_bytes(raw[8:10], "little")
        header = raw[10 : 10 + hlen].decode("latin1")
    else:
        hlen = int.from_bytes(raw[8:12], "little")
        header = raw[12 : 12 + hlen].decode("latin1")
    for required in ("'descr'", "'fortran_order'", "'shape'"):
        if required not in header:
            findings.append(f"{task_id}: NPY header lacks {required}")
    for banned in ("pickle", "private", "seed"):
        if banned in header.lower():
            findings.append(f"{task_id}: NPY header mentions {banned!r}")


def _check_text(task_id: str, case: PublicCase, texts: dict[str, str], provenance: dict | None) -> list[str]:
    findings: list[str] = []
    blob = "\n".join(texts.values())
    for word in _FORBIDDEN_SUBSTRINGS:
        if word in blob:
            findings.append(f"{task_id}: public text contains {word!r}")
    if os.path.isabs(case.recording_handle) or "/" in case.recording_handle:
        findings.append(f"{task_id}: recording_handle looks like a path")
    for value in texts.values():
        if os.path.isabs(value.strip().strip('"')):
            findings.append(f"{task_id}: public text contains an absolute path")
    if provenance is not None:
        seed = str(provenance["case_spec"]["seed"])
        # Short seeds collide with digest/sample substrings by chance; a seed
        # only leaks meaningfully when it is long enough to be distinctive.
        if len(seed) >= 6 and seed in blob:
            findings.append(f"{task_id}: public text contains the generation seed")
        variant = provenance.get("variant", "")
        # 'clean' is also natural goal prose ("20 clean seconds"), so it is
        # only flagged as a quoted token; other variant names never occur legitimately.
        if variant and variant != "clean" and variant in blob:
            findings.append(f"{task_id}: public text contains the variant name {variant!r}")
        if variant == "clean" and '"clean"' in blob:
            findings.append(f"{task_id}: public text contains the variant name 'clean'")
        for key in provenance.get("recipe", {}):
            if f'"{key}"' in blob and f'"{key}":' in blob:
                findings.append(f"{task_id}: public text contains recipe key {key!r}")
        for latent_key, latent_value in provenance.get("latents", {}).items():
            if latent_key == "platform":
                continue
            rendered = repr(float(latent_value))
            if rendered in blob or str(latent_value) in blob:
                findings.append(f"{task_id}: public text contains latent value {latent_key}")
        supplied = provenance.get("supplied_flags", {})
        if case.bad_channels != list(supplied.get("bad_channels", [])):
            findings.append(f"{task_id}: bad_channels differ from supplied flags")
        case_spans = sorted((s.start, s.end) for s in case.bad_spans)
        prov_spans = sorted((s["start"], s["end"]) for s in supplied.get("bad_spans", []))
        if case_spans != prov_spans:
            findings.append(f"{task_id}: bad_spans differ from supplied flags")
        seed_int = int(provenance["case_spec"]["seed"])
        for candidate in (
            f"{seed_int:x}",
            hashlib.sha256(str(seed_int).encode()).hexdigest(),
            hashlib.sha256(str(seed_int).encode()).hexdigest()[:12],
        ):
            if candidate and (candidate in task_id or candidate in case.recording_handle):
                findings.append(f"{task_id}: task_id/recording_handle derivable from seed")
    return findings
