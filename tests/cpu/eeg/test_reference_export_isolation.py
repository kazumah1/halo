"""The export isolation audit flags each way a training row can reach a development cohort and passes a clean one."""

import json
from hashlib import sha256

import pytest

from projects.eeg.evaluation.analytic import build_alpha_recording
from projects.eeg.evaluation.cases import write_public_case
from projects.eeg.evaluation.export_isolation import audit_export

SECONDS = "Compare alpha power, eyes closed versus eyes open. Require 20 clean seconds per condition."
WINDOWS = (
    "Compare alpha power, eyes closed versus eyes open. Each condition needs at least ten clean 2-second windows."
)
CHANNELS = ("O1", "O2", "P3", "P4")


def _recording(power):
    return build_alpha_recording({"C1": power, "C2": 10.0}, channels=CHANNELS)


def _row(case, extra=""):
    user = f"{case.goal}\nRecording handle: {case.recording_handle}{extra}"
    return {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": user}], "tools": []}


@pytest.fixture
def world(tmp_path):
    dev_root = tmp_path / "dev" / "public"
    dev = write_public_case(dev_root, "dev-1", _recording(5.0), "alpha_compare", SECONDS + " Use posterior channels.")
    dataset = tmp_path / "dev" / "development.jsonl"
    dataset.write_text(json.dumps({"task_id": dev.task_id}) + "\n")
    collection = tmp_path / "collection"
    public = collection / "public"
    cases = {
        "clean": write_public_case(public, "clean", _recording(6.0), "alpha_compare", SECONDS),
        "same-goal": write_public_case(
            public, "same-goal", _recording(7.0), "alpha_compare", dev.goal.replace(" ", "  ")
        ),
        "same-recording": write_public_case(public, "same-recording", _recording(5.0), "alpha_compare", SECONDS),
        "windows": write_public_case(public, "windows", _recording(8.0), "alpha_compare", WINDOWS),
        "names-dev": write_public_case(public, "names-dev", _recording(9.0), "alpha_compare", SECONDS),
    }
    write_public_case(public, "dev-1", _recording(5.0), "alpha_compare", dev.goal)
    cases["dev-1"] = dev
    return tmp_path, collection, cases, {"original": (dev_root, dataset)}


def _export(tmp_path, rows):
    export = tmp_path / "export"
    export.mkdir()
    data = "".join(json.dumps(row) + "\n" for _, row in rows).encode()
    (export / "train.jsonl").write_bytes(data)
    provenance = [{"task_id": t, "lineage_id": f"l-{t}", "split": "train"} for t, _ in rows]
    manifest = {"rows": {"train": {"count": len(rows), "sha256": sha256(data).hexdigest()}}, "provenance": provenance}
    (export / "manifest.json").write_text(json.dumps(manifest))
    return export


def test_a_clean_export_has_no_findings(world):
    tmp_path, collection, cases, cohorts = world
    report = audit_export(_export(tmp_path, [("clean", _row(cases["clean"]))]), collection, cohorts)
    assert report["findings"] == [] and report["rows"] == 1
    assert report["wording"] == {"seconds": 1} and report["cohorts"] == {"original": 1}


def test_each_leak_is_flagged_on_its_own_row(world):
    tmp_path, collection, cases, cohorts = world
    rows = [
        ("same-goal", _row(cases["same-goal"])),
        ("same-recording", _row(cases["same-recording"])),
        ("windows", _row(cases["windows"])),
        ("names-dev", _row(cases["names-dev"], extra="\nSee also rec-dev-1.")),
        ("dev-1", _row(cases["dev-1"])),
    ]
    report = audit_export(_export(tmp_path, rows), collection, cohorts)
    flagged = {f["task_id"]: set(f) - {"task_id", "lineage_id"} for f in report["findings"]}
    assert flagged == {
        "same-goal": {"shared_goal"},
        "same-recording": {"shared_recording"},
        "windows": {"held_out_wording"},
        "names-dev": {"names_development_id"},
        "dev-1": {"development_task", "shared_recording", "shared_goal", "names_development_id"},
    }
    assert report["counts"]["shared_recording"] == 2


def test_a_row_whose_prompt_lacks_its_goal_is_flagged(world):
    tmp_path, collection, cases, cohorts = world
    row = _row(cases["clean"])
    row["messages"][1]["content"] = "something else"
    report = audit_export(_export(tmp_path, [("clean", row)]), collection, cohorts)
    assert report["counts"] == {"goal_missing_from_prompt": 1}


def test_an_export_whose_bytes_differ_from_its_manifest_is_refused(world):
    tmp_path, collection, cases, cohorts = world
    export = _export(tmp_path, [("clean", _row(cases["clean"]))])
    (export / "train.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="differs from the export manifest"):
        audit_export(export, collection, cohorts)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
