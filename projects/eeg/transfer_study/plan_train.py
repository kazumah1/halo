"""Build training-only, replay-checked spectral demonstrations from independently varied requests."""

import json
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID

import numpy as np

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import AnalysisPlan, CaseSpec, VerifierSpec
from projects.eeg.data.demonstrations import _dispatch, verify_trajectory
from projects.eeg.data.export_contract import build_contract, contract_sha256
from projects.eeg.environment.episode import SpectralEpisode
from projects.eeg.generation import signals
from projects.eeg.generation.cases import generate_case

CONTRACT = build_contract("v4")
STEMS = [
    "Calculate {roi} alpha in dB for {a} compared with {b}.",
    "Take {b} as baseline. How strong is {a} alpha in dB on {roi} channels?",
    "From the {roi} leads, give the log power ratio for alpha, numerator {a}, denominator {b}.",
    "For the {roi} region, I need alpha power in {a} against a reference of {b}.",
    "Start with {b} as the reference and measure {a} alpha in decibels using the {roi} montage.",
    "Use {roi} sensors to measure the alpha change from {b} to {a}, in dB.",
]


def trace(root, case, plan, minimum, prng):
    ep = SpectralEpisode(root, case, contract_version="v4")
    h = case.recording_handle
    msgs = [
        {"role": "system", "content": CONTRACT.system_prompt},
        {
            "role": "user",
            "content": CONTRACT.user_template.format(goal=case.goal, recording_handle=h),
        },
    ]

    def call(name, **args):
        call_id = f"chatcmpl-tool-{prng.getrandbits(64):016x}"
        fn = {"name": name, "arguments": json.dumps(args)}
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"function": fn, "id": call_id, "type": "function"}],
            }
        )
        out = _dispatch(ep, name, args)
        msgs.append({"role": "tool", "name": name, "tool_call_id": call_id, "content": out})
        return json.loads(out)

    call("inspect_recording", recording_handle=h)
    qc = call(
        "summarize_qc",
        recording_handle=h,
        roi_profile=plan.roi_profile,
        apply_supplied_flags=plan.apply_supplied_flags,
    )
    pid = None
    data = qc
    if not qc["abstention_reason"]:
        tool_plan = plan.model_dump(exclude={"minimum_count"}) | {"minimum": minimum}
        pid = call("commit_plan", recording_handle=h, qc_id=qc["qc_id"], plan=tool_plan)["plan_id"]
        data = call("compute_spectrum", plan_id=pid)
    reason = data["abstention_reason"]
    fields = [
        "condition_values",
        "condition_unit",
        "contrast_value",
        "contrast_unit",
        "direction",
    ]
    sub = dict(
        task_id=case.task_id,
        plan_id=pid,
        status="abstain" if reason else "ok",
        condition_labels=[] if reason else plan.contrast,
        **{k: None if reason else data[k] for k in fields},
        abstention_reason=reason,
        receipt_id=data.get("receipt_id", qc["qc_id"]),
    )
    call("submit_result", submission=sub)
    return msgs, reason


def generate(path, work):
    rng = np.random.default_rng(918273)
    prng = Random(41235)
    counts = Counter()
    provenance = []
    rows = []
    variants = [
        "clean",
        "artifact_windows",
        "supplied_flags",
        "insufficient_windows",
        "supplied_flags",
        "flat_channel",
        "unresolvable_power",
        "missing_roi_channel",
        "supplied_flags",
    ]
    settings = (
        list(
            product(
                ["posterior4", "occipital2"],
                [False, True],
                [False, True],
                [10, 20],
                ["windows", "seconds"],
            )
        )
        * 4
    )
    settings += list(
        product(
            ["posterior4", "occipital2"],
            [False, True],
            [False, True],
            [10, 20],
            ["windows"],
        )
    )
    prng.shuffle(settings)
    for i, (roi, reverse, flags, n, unit) in enumerate(settings):
        task = "t-" + sha256(f"plan-sft-v1:{i}".encode()).hexdigest()[:24]
        lineage = f"plan-train-v1-{i:03}"
        recipe = signals.sample_recipe(rng, variants[i % len(variants)])
        order = ["eyes_closed", "eyes_open"][:: (-1 if reverse else 1)]
        plan = AnalysisPlan(
            protocol_id="alpha_welch_v0",
            roi_profile=roi,
            contrast=order,
            condition_map=signals.resolve_public_map(recipe),
            minimum_count=n,
            apply_supplied_flags=flags,
        )
        spec = CaseSpec(
            seed=880000 + i,
            lineage_id=lineage,
            task_id=task,
            family="alpha_compare",
            split="train",
            plan=plan,
            parameters=recipe.to_parameters(),
        )
        bundle = generate_case(spec, work)
        case = load_public_case(work / "public", task)
        a, b = (x.replace("_", " ") for x in order)
        goal = prng.choice(STEMS).format(roi="posterior" if roi == "posterior4" else "occipital", a=a, b=b)
        amount = n if unit == "windows" else 2 * n
        numeral = prng.choice([str(amount), {10: "ten", 20: "twenty", 40: "forty"}[amount]])
        text = (
            prng.choice(["two-second windows", "2 s windows", "windows of two seconds each"])
            if unit == "windows"
            else "seconds"
        )
        goal += f" For each state, insist on {numeral} usable {text}."
        goal += " " + prng.choice(
            [
                "Respect all supplied QC marks.",
                "Use the annotated exclusions.",
                "Remove segments and channels marked bad.",
            ]
            if flags
            else [
                "Disregard supplied flags.",
                "Treat bad annotations as advisory only.",
                "Skip the provided artifact marks.",
            ]
        )
        case = case.model_copy(update={"goal": goal})
        (Path(bundle.public_dir) / "case.json").write_text(case.model_dump_json())
        with patch(
            "projects.eeg.environment.episode.uuid4",
            side_effect=lambda: UUID(int=prng.getrandbits(128), version=4),
        ):
            messages, reason = trace(work / "public", case, plan, {"amount": amount, "unit": unit}, prng)
        verifier = VerifierSpec.model_validate_json(Path(bundle.verifier_ref).read_bytes())
        record = {
            "task_id": task,
            "input_digest": case.input_digest,
            "contract_sha256": contract_sha256(CONTRACT),
            "messages": messages,
        }
        (work / "log").write_text(json.dumps(record))
        grade = verify_trajectory(case, verifier, work / "log", work / "public", CONTRACT)
        if not grade.success:
            raise ValueError((task, grade))
        counts[reason or "answer"] += 1
        provenance.append(
            {
                "split": "train",
                "task_id": task,
                "lineage_id": lineage,
                "input_digest": case.input_digest,
                "seed": spec.seed,
                "signal_fingerprint": json.loads(Path(bundle.provenance_ref).read_bytes())["signal_fingerprint"],
                "goal": goal,
            }
        )
        rows.append({"messages": messages, "tools": CONTRACT.tools})
    if len({p["input_digest"] for p in provenance}) != 144:
        raise ValueError("Duplicate signal")
    path.mkdir()
    payload = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    (path / "train.jsonl").write_bytes(payload)
    (path / "test.jsonl").write_bytes(b"")
    info = {
        "contract_sha256": contract_sha256(CONTRACT),
        "rows": {
            "train": {"count": len(rows), "sha256": sha256(payload).hexdigest()},
            "test": {"count": 0, "sha256": sha256(b"").hexdigest()},
        },
        "provenance": provenance,
    }
    (path / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        generate(Path("export"), Path(temp))
