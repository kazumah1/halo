"""Run predeclared arms using the existing verifier. One cohort mounted at /pilot."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

from projects.eeg.halo.node_score import run_score, verify_inputs


def run(
    panel,
    output,
    url,
    original,
    candidate,
    *,
    pilot=Path("/pilot"),
    freeze_path=Path("/freeze.json"),
    locked=Path("/locked"),
    only_seed=None,
    replica=None,
):
    root = pilot
    info = {}
    composition = panel in ("composition", "composition-plain")
    if composition and (replica is not None or original == candidate):
        raise ValueError("Use two different fold adapters")
    for name, receipt in (("original", original), ("candidate", candidate)):
        bundle = locked / name / "serving"
        freeze, identity, record = verify_inputs(root.resolve(strict=True), freeze_path, bundle, receipt)
        if (
            freeze["split"] != "development"
            or record["seed"] != (replica if replica and name == "candidate" else 42)
            or record["step"] != (64 if composition or name == "candidate" else 24)
        ):
            raise ValueError("Unexpected cohort or checkpoint")
        info[name] = (bundle, receipt, record)
    if not url:
        return
    output.mkdir(exist_ok=True)
    for offset, seed in enumerate((1042, 1043, 1044)):
        if only_seed is not None and seed != only_seed:
            continue
        order = ["candidate"] if replica else ["base", "original", "candidate"]
        prompts = [True] if panel in ("filtered", "balanced", "blind", "lemon") or replica else [True, False]
        for checklist in [panel == "composition"] if composition else prompts:
            for model in order[offset:] + order[:offset]:
                arm = (
                    ("base" if model == "base" else "trained")
                    if not checklist
                    else ("checklist" if model == "base" else "trained_checklist")
                )
                label = {"original": "even", "candidate": "odd"}.get(model, model) if composition else model
                folder = output / str(seed) / label
                folder.mkdir(parents=True, exist_ok=True)
                bundle, receipt, record = info["candidate" if model == "candidate" else "original"]
                request = argparse.Namespace(
                    arm=arm,
                    cohort=root,
                    bundle=bundle,
                    receipt_sha256=receipt,
                    sampling_seed=seed,
                    base_url=url,
                    output_dir=folder,
                    protected_hf_job=urlsplit(url).hostname not in {"localhost", "127.0.0.1", "::1"},
                )
                score = run_score(request, freeze, identity, record)
                (folder / f"{arm}-score.json").write_text(json.dumps(score, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("panel", "candidate", "original"):
        parser.add_argument("--" + field, required=True)
    parser.add_argument("--url")
    parser.add_argument("--only-seed", type=int, choices=(1042, 1043, 1044))
    parser.add_argument("--replica", type=int, choices=(43, 44))
    parser.add_argument("--output", type=Path, default=Path("/results"))
    run(**vars(parser.parse_args()))
