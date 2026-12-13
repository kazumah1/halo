"""Fetch the first 24 subjects' baselines only. Verify against PhysioNet v1.0.0."""

import hashlib
import subprocess
from pathlib import Path

url = "https://physionet.org/files/eegmmidb/1.0.0/"


def get(name, target):
    subprocess.run(
        [
            "curl",
            "--retry",
            "3",
            "--max-time",
            "60",
            "-fsSL",
            url + name,
            "-o",
            str(target),
        ],
        check=True,
    )


if not Path("hashes").exists():
    get("SHA256SUMS.txt", "hashes")
expected = {p.removeprefix("./"): h for h, p in (x.split() for x in Path("hashes").read_text().splitlines())}
for i in range(1, 25):
    for r in [1, 2]:
        f = Path(f"S{i:03}R{r:02}.edf")
        path = f"S{i:03}/{f}"
        if not f.exists():
            get(path, f)
        if hashlib.sha256(f.read_bytes()).hexdigest() != expected[path]:
            raise ValueError(f)
