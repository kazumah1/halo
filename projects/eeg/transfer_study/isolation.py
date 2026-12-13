import json
import re
import sys
from hashlib import sha256
from pathlib import Path

from projects.eeg.evaluation.export_isolation import normalize_goal
from projects.eeg.halo.bundle import verify_pilot_bundle


def words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def digest(v):
    return sha256(str(v).encode()).hexdigest()


def check(root):
    original = json.loads(
        (Path(__file__).resolve().parents[3] / "agent-docs/eeg/release/evidence/export-hashes.json").read_bytes()
    )
    training = json.loads(Path("export/manifest.json").read_bytes())
    assert digest_bytes(Path("export/train.jsonl")) == training["rows"]["train"]["sha256"]
    train = training["provenance"]
    for p in train:
        p["normalized_goal"] = normalize_goal(p["goal"])
    index = {k: set(vals) | {digest(p[k]) for p in train} for k, vals in original.items()}
    observed = {k: set() for k in index}
    maximum = 0
    identity = verify_pilot_bundle(root / "pilot", root / "frozen/freeze.json")
    tasks = json.loads((root / "data/private/manifest.json").read_bytes())["tasks"]
    for row in tasks:
        task = row["task_id"]
        if (root / "data/private/provenance").exists():
            row["signal_fingerprint"] = json.loads((root / f"data/private/provenance/{task}.json").read_bytes())[
                "signal_fingerprint"
            ]
        goal = json.loads((root / f"pilot/public/{task}/case.json").read_bytes())["goal"]
        row["normalized_goal"] = normalize_goal(goal)
        for k in index:
            if k in row:
                observed[k].add(digest(row[k]))
        a = words(goal)
        for p in train:
            b = words(p["goal"])
            maximum = max(maximum, len(a & b) / len(a | b))
    n = {k: len(observed[k] & index[k]) for k in index if observed[k]}
    size = 40 if root.name == "balanced" else 24
    if any(n.values()) or len(tasks) != size * 2 or len(observed["input_digest"]) != size or maximum >= 0.8:
        raise ValueError((n, maximum))
    return {
        "identity": identity,
        "overlaps": n,
        "maximum_candidate_word_set_jaccard": maximum,
        "pairs_sha256": digest_bytes(root / "data/trusted/pairs.json"),
    }


def digest_bytes(p):
    return sha256(p.read_bytes()).hexdigest()


if __name__ == "__main__":
    result = {name: check(Path(name)) for name in ("synthetic", "real", "filtered", "balanced")}
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
