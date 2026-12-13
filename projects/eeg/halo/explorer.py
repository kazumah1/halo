"""Build an offline browser for the synthetic fixed-adapter follow-up only."""

import argparse
import contextlib
import json
from hashlib import sha256
from pathlib import Path

from projects.eeg.evaluation.pair_transfer import decision_record, load_cohort, read_archive
from projects.eeg.evaluation.text_recovery import score
from projects.eeg.halo.fixed_adapter import ARMS, SEEDS
from projects.eeg.halo.release_eval import EVIDENCE

TOOLS = ("inspect_recording", "summarize_qc", "commit_plan", "compute_spectrum", "submit_result")


def describe(public, item, task, row):
    checks = decision_record(row, task)
    clients = score(public, item, row)
    events = []
    for message in row["messages"]:
        if message["role"] == "assistant":
            actions = message.get("tool_calls") or []
            if not actions:
                events.append("text")
            for action in actions:
                name = action["function"]["name"]
                events.append(name if name in TOOLS else "unknown")
        elif message["role"] == "user" and events:
            events.append("reminder")
    return {
        "native": checks["success"],
        "direct": checks["success_without_nudge"],
        "decision": checks["correct_decision_reached"],
        "client": clients["context_direct"],
        "fallback": clients["context_fallback"],
        "events": events,
        "tokens": int(row["stats"]["completion_tokens"]),
        "calls": int(row["stats"]["tool_calls"]),
        "reason": row["info"]["eeg_grade_reason"],
        "truncated": checks["truncated"],
    }


def transcript(row, label, seed, arm, goal):
    """Keep the public exchange only. Never copy provider metadata or evaluator internals."""
    turns = []
    for message in row["messages"]:
        role = message["role"]
        if role == "system":
            continue
        if role not in {"user", "assistant", "tool"}:
            raise ValueError("Unexpected role")
        content = message.get("content") or ""
        if role in {"assistant", "tool"} and content:
            with contextlib.suppress(ValueError):
                content = json.loads(content)
        turn = {"role": role, "content": content}
        if role == "tool":
            turn["name"] = message["name"]
        if message.get("tool_calls"):
            calls = []
            for action in message["tool_calls"]:
                function = action["function"]
                args = function["arguments"]
                with contextlib.suppress(ValueError):
                    args = json.loads(args)
                calls.append({"name": function["name"], "arguments": args})
            turn["tool_calls"] = calls
        turns.append(turn)
    return {
        "case": label,
        "goal": goal,
        "seed": seed,
        "arm": "adapter" if arm == "trained" else "base",
        "turns": turns,
        "grade": row["info"]["eeg_grade_reason"],
        "success": row["success"],
        "success_without_reminder": row["success"] and not row["info"].get("eeg_submission_nudged"),
    }


def build(pilot, pairs, archives, report, *, trajectories=None):
    lock = json.loads((EVIDENCE / "fixed-isolation.json").read_bytes())
    public = pilot / "public"
    data = (pilot / "trusted/development.jsonl").read_bytes()
    if (
        sha256(data).hexdigest() != lock["identity"]["dataset_sha256"]
        or sha256(pairs.read_bytes()).hexdigest() != lock["pairs_sha256"]
    ):
        raise ValueError("Only the designated synthetic development cases may be shown")
    manifest = json.loads(pairs.read_bytes())
    labels = {
        tid: f"Pair {n:02d} · {letter}"
        for n, pair in enumerate(manifest["pairs"], 1)
        for letter, tid in zip("AB", pair["tasks"], strict=True)
    }
    records = []
    tasks = load_cohort(public, data, manifest)
    items = {item["task_id"]: item for item in map(json.loads, data.splitlines())}
    shown = {
        tid: {"goal": items[tid]["prompt"], "expected": task["expected"], "contrast": task["contrast"], "runs": []}
        for tid, task in tasks.items()
    }
    if ARMS != ("base", "trained", "checklist") or SEEDS != (1042, 1043, 1044):
        raise ValueError("Update the labels before changing the protocol")
    for index, seed in enumerate(SEEDS):
        for arm in ARMS:
            raw = (archives / str(seed) / f"{arm}-trajectories.jsonl").read_bytes()
            if sha256(raw).hexdigest() != report["comparison"]["arms"][arm]["archive_sha256"][index]:
                raise ValueError("Unverified archive")
            _, rows = read_archive(raw)
            if len(rows) != len(tasks) or {r["id"] for r in rows} != set(tasks):
                raise ValueError("Missing or duplicate model output")
            for row in rows:
                tid = row["id"]
                if trajectories and arm in {"base", "trained"}:
                    records.append(transcript(row, labels[tid], seed, arm, shown[tid]["goal"]))
                shown[tid]["runs"].append(describe(public, items[tid], tasks[tid], row))
    result = [
        {"relation": pair["pair_type"], "tasks": [shown[tid] for tid in pair["tasks"]]} for pair in manifest["pairs"]
    ]
    if [p["relation"] for p in result] != [
        kind for kind in ("invariant", "reversed", "count_threshold") for _ in range(8)
    ]:
        raise ValueError("Unexpected pair order")
    for arm_index, arm in enumerate(ARMS):
        for index, rep in enumerate(report["comparison"]["arms"][arm]["pairs"]):
            n = sum(all(t["runs"][index * 3 + arm_index]["decision"] for t in pair["tasks"]) for pair in result)
            if n != rep["correct_decision_reached"]:
                raise ValueError("Decision totals disagree with the report")
        for key, metric in (
            ("native", "native"),
            ("direct", "native_direct"),
            ("client", "context_direct"),
            ("fallback", "context_fallback"),
        ):
            count = sum(
                all(t["runs"][i][key] for t in pair["tasks"]) for pair in result for i in range(arm_index, 9, 3)
            )
            if count != report["clients"]["counts"][arm]["pairs"][metric]:
                raise ValueError("Displayed totals disagree with the report")
    if trajectories:
        with trajectories.open("x") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trajectories", type=Path, help="New destination for the base and adapter exchanges")
    args = parser.parse_args()
    root = args.scratch
    data = build(
        root / "pilot",
        root / "data/trusted/pairs.json",
        root / "archives",
        json.loads((root / "report.json").read_bytes()),
        trajectories=args.trajectories,
    )
    template = (EVIDENCE.parent / "explorer.template.html").read_text()
    args.output.write_text(
        template.replace("__RECORDINGS__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c"))
    )
