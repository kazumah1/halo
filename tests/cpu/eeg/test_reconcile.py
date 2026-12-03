import hashlib
import json

import numpy as np
import pytest

from projects.eeg.halo.reconcile import reconcile_dataset
from projects.eeg.halo.smoke_inputs import build_smoke_inputs


@pytest.mark.parametrize("mutate", [False, True])
def test_three_spectral_paths_agree_on_saved_bytes(tmp_path, mutate):
    root = tmp_path / "smoke"
    build_smoke_inputs(root)
    dataset = root / "trusted/smoke.jsonl"
    if mutate:
        path = root / "public/alpha_forward"
        test_signal = np.load(path / "signal.npy")
        test_signal[0, 0] = np.nan
        np.save(path / "signal.npy", test_signal)
        digest = hashlib.sha256((path / "signal.npy").read_bytes()).hexdigest()
        case = json.loads((path / "case.json").read_bytes())
        case.update(input_digest=digest, bad_spans=[{"start": 0, "end": 500}])
        (path / "case.json").write_text(json.dumps(case))
        rows = [json.loads(line) for line in dataset.read_text().splitlines()]
        verifier = json.loads(rows[0]["verifier_spec"])
        rows[0]["verifier_spec"] = json.dumps(verifier | {"input_digest": digest})
        dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = reconcile_dataset(root / "public", dataset)
    assert report["cases"] == report["agreed"] == 2, report


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
