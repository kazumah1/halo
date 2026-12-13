"""Run predeclared arms using the existing verifier. One cohort mounted at /pilot."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

from projects.eeg.halo.node_score import run_score, verify_inputs


def run(panel, output, url, original, candidate):
    root = Path("/pilot")
    output.mkdir(exist_ok=True)
    info = {}
    for name, receipt in (("original", original), ("candidate", candidate)):
        bundle = Path("/locked") / name / "serving"
        freeze, identity, record = verify_inputs(root, Path("/freeze.json"), bundle, receipt)
        if (
            freeze["split"] != "development"
            or record["seed"] != 42
            or record["step"] != {"candidate": 64, "original": 24}[name]
        ):
            raise ValueError("Unexpected cohort or checkpoint")
        info[name] = (bundle, receipt, record)
    if not url:
        return
    for offset, seed in enumerate((1042, 1043, 1044)):
        order = ["base", "original", "candidate"]
        for checklist in [True] if panel in ("filtered", "balanced") else [True, False]:
            for model in order[offset:] + order[:offset]:
                arm = (
                    ("base" if model == "base" else "trained")
                    if not checklist
                    else ("checklist" if model == "base" else "trained_checklist")
                )
                folder = output / str(seed) / model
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
    parser.add_argument("--output", type=Path, default=Path("/results"))
    run(**vars(parser.parse_args()))
