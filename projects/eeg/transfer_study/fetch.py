"""Fetch the first 24 baselines or the full baseline set. Verify against PhysioNet v1.0.0."""

import argparse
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


def download(last):
    if not Path("hashes").exists():
        get("SHA256SUMS.txt", "hashes")
    expected = {p.removeprefix("./"): h for h, p in (x.split() for x in Path("hashes").read_text().splitlines())}
    for i in range(1, last + 1):
        for r in [1, 2]:
            f = Path(f"S{i:03}R{r:02}.edf")
            path = f"S{i:03}/{f}"
            if not f.exists():
                partial = f.with_suffix(".partial")
                get(path, partial)
                if hashlib.sha256(partial.read_bytes()).hexdigest() != expected[path]:
                    raise ValueError(path)
                partial.replace(f)
            if hashlib.sha256(f.read_bytes()).hexdigest() != expected[path]:
                raise ValueError(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-baselines", action="store_true")
    download(109 if parser.parse_args().all_baselines else 24)
