"""Build the static case explorer from the archived synthetic trajectories."""

import json
import sys
from pathlib import Path

import numpy as np


def read(p):
    return json.loads(p.read_text())


def summary(row):
    sample = row["samples"][0]
    tools = {}
    for m in sample["trajectory"]["messages"]:
        if m["role"] == "tool" and m["content"].startswith("{"):
            reply = json.loads(m["content"])
            if "error" not in reply:
                tools[m["name"]] = reply
        if m["role"] == "assistant":
            for arg in m.get("tool_calls", []):
                f = arg["function"]
                if f["name"] == "commit_plan":
                    plan = json.loads(f["arguments"])["plan"]
                    tools["plan"] = plan
    calc = tools.get("compute_spectrum", {})
    pl = tools.get("plan", {})
    return {
        "ok": sample["success"],
        "n": tools.get("commit_plan", {}).get("minimum_count"),
        "c": pl.get("contrast"),
        "r": pl.get("roi_profile"),
        "f": pl.get("apply_supplied_flags"),
        "v": calc.get("contrast_value"),
        "a": calc.get("accepted_counts"),
        "p": calc.get("condition_values"),
        "b": calc.get("abstention_reason"),
        "s": bool(tools.get("submit_result", {}).get("recorded")),
    }


def load(kit, seed, arm):
    p = (
        kit
        / "archives/synthetic"
        / str(seed)
        / arm
        / ("checklist-results.json" if arm == "base" else "trained_checklist-results.json")
    )
    return {r["id"]: summary(r) for r in read(p)}


def generate(kit: Path, study: Path):
    root = kit / "cohorts/synthetic"
    truth = {
        x["task_id"]: json.loads(x["verifier_spec"])["required_plan"]
        for x in map(json.loads, (root / "pilot/trusted/development.jsonl").read_text().splitlines())
    }
    pairs = read(root / "data/trusted/pairs.json")["pairs"]
    data = read(study / "results/synthetic.json")["results"]
    arms = ["base", "original", "candidate"]
    seeds = [1042, 1043, 1044]
    archives = {s: [load(kit, s, a) for a in arms] for s in seeds}
    reports = [{(t["seed"], t["recording"]): t for t in data[a + "_checklist"]["trials"]} for a in arms]
    out = []
    for pair in pairs:
        t = pair["tasks"]
        name = pair["lineage"]
        a = root / "pilot/public" / t[0]
        meta = read(a / "case.json")
        assert meta["input_digest"] == read(root / "pilot/public" / t[1] / "case.json")["input_digest"]
        first = meta["spans"][0]
        assert first["end"] - first["start"] >= 500
        traces = np.load(a / "signal.npy")[
            [meta["channel_names"].index(c) for c in ("O1", "O2")], first["start"] : first["start"] + 500
        ]
        sig = [[round(float(v) * 1e6, 2) if np.isfinite(v) else None for v in row] for row in traces]
        out.append(
            {
                "id": name.split("dev-")[1],
                "state": meta["condition_map"][first["code"]],
                "trace": sig,
                "goals": [read(root / "pilot/public" / q / "case.json")["goal"] for q in t],
                "tasks": t,
                "ref": [truth[q] for q in t],
                "trials": [[[maps[q] for maps in archives[s]] for q in t] for s in seeds],
                "recovery": [reports[0][s, name]["verbatim_direct"] for s in seeds],
            }
        )
        for s in seeds:
            for maps, rep in zip(archives[s], reports, strict=True):
                assert all(maps[q]["ok"] for q in t) == rep[s, name]["native"]
    assert len(out) == 24
    Path("cases.js").write_text("const CASES=" + json.dumps(out, separators=(",", ":"), allow_nan=False) + ";\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: space_data.py KIT STUDY")
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
