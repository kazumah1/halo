"""Prompt-only oddball transfer. Convert locally and score model SQL only in an isolated offline container."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest
from itertools import product
from pathlib import Path
from statistics import fmean

import numpy as np

from projects.eeg.lab import external_erp as erp
from projects.eeg.lab import ministral_confirm as confirm
from projects.eeg.lab import (
    paired_grade,
    paired_study,
    paired_tasks,
    paired_transfer,
    program_run,
    program_score,
    task,
)

LOCK = Path(__file__).with_name("paired_oddball_lock.json")
_SITES = {"visual": ("Cz", "Pz", "Fz"), "auditory": ("Fz", "FC1", "FC2")}
_NAMES = {"visual": ("target", "standard"), "auditory": ("rare", "frequent")}
_WINDOWS = {"visual": erp.VISUAL_WINDOWS, "auditory": erp.AUDITORY_WINDOWS}


@lru_cache
def design():
    cases = {}
    for paradigm, sites in _SITES.items():
        names = _NAMES[paradigm]
        for i, (site, summary, minimum) in enumerate(product(sites, ("mean", "peak"), (20, 35))):
            for report, follow in paired_transfer.QUESTIONS.items():
                for direction, order in product(range(2), repeat=2):
                    a, b = names[:: -1 if direction else 1]
                    spec = {
                        "first": a,
                        "second": b,
                        "channel": site,
                        "summary": summary,
                        "minimum": minimum,
                        "metric": "erp",
                        "limit": 100,
                        "report": report,
                    }
                    question = (
                        f"For the {paradigm} oddball at {site}, subtract {b} from {a}. "
                        f"Use the {summary} ERP across trials. Keep artifact at or below 100 microvolts "
                        f"and require at least {minimum} retained trials per condition. {follow}"
                    )
                    prompt = paired_tasks.prompt(spec, question, names[:: -1 if order else 1])
                    prompt = (
                        prompt.replace(
                            "All baselines are positive.",
                            "Baseline and response are signed window means in microvolts.",
                        )
                        .replace(
                            "Power means 100.0 * (response - baseline) / baseline per trial.",
                            "Use ERP only. Do not divide by the baseline.",
                        )
                        .replace(
                            "first condition summary minus second condition summary",
                            "the signed difference of condition summaries in the requested subtraction direction",
                        )
                    )
                    cases[f"{paradigm}-{i}-{report}-{direction}-{order}"] = spec, prompt
    return cases


def requests(base=False):
    template = paired_study.requests()[0][1]
    if template["seed"] != 1042:
        raise ValueError("Unexpected sampling seed")
    jobs = []
    for arm in ("base", "varied") if base else ("varied",):
        for name, (_, prompt) in design().items():
            body = template | {"messages": [{"role": "user", "content": prompt}]}
            jobs.append((program_run.key({"id": name}, arm, 1, body) | {"group": "sql"}, body))
    return jobs


def freeze():
    return {
        "tasks": task.fingerprint(design()),
        "requests": task.fingerprint(requests(True)),
        "sources": {"visual": erp.VISUAL_HASH, "auditory": erp.AUDITORY_HASH},
        "windows": json.loads(task.encode(_WINDOWS)),
        "batch": confirm.BATCH,
    }


def generate(serving, answers, base=False):
    digest = json.loads((serving / "checkpoint.json").read_bytes())["adapter"]["adapter_model.safetensors"]
    confirm.generate(serving / "adapter", answers, requests=requests(base), retrained_sha256=digest)


def _extract(person, paradigm, channels, events):
    windows = _WINDOWS[paradigm]
    tables = {name: [] for name, _, _ in windows}
    stop = 200 if paradigm == "auditory" else 400
    for trial, (onset, cue) in enumerate(events, 1):
        if onset < 100 or onset + stop > channels.shape[1]:
            continue
        epoch = channels[:, onset - 100 : onset + stop]
        ranges = np.ptp(epoch, axis=1)
        for i, site in enumerate(_SITES[paradigm]):
            if ranges[i] < 0.5:
                continue
            baseline = float(epoch[i, :100].mean())
            artifact = float(max(ranges[i], ranges[-1]))
            for name, start, end in windows:
                response = float(epoch[i, start:end].mean())
                tables[name].append((person, cue, site, trial, baseline, response, artifact))
    return tables


def _check(tables, original):
    cells = defaultdict(list)
    for name, rows in tables.items():
        for _, cue, site, _, baseline, response, artifact in rows:
            if artifact <= 100:
                cells[name, cue, site].append(response - baseline)
    for row in original:
        values = cells[row["feature"], row["condition"], row["site"]]
        if len(values) != row["n"] or round(fmean(values), 1) != row["value"]:
            raise ValueError("Trial counts or rounded ERP means differ from original extraction")
    if len(cells) != len(original) or len(original) != 12:
        raise ValueError("Incomplete window, site or condition grid")


def _convert(root, paradigm):
    auditory = paradigm == "auditory"
    erp.verify_sources(root, auditory)
    tables = {name: [] for name, _, _ in _WINDOWS[paradigm]}
    for slot in range(24):
        with erp.source(root, slot, "events.tsv", auditory).open() as stream:
            events = list((erp.tones if auditory else erp.trials)(list(csv.DictReader(stream, delimiter="\t"))))
        channels = erp._signals(root, slot, auditory)
        person = f"P{slot + (25 if auditory else 1):02d}"
        current = _extract(person, paradigm, channels, events)
        _check(current, erp.measurements(channels, events, auditory))
        for name in tables:
            tables[name].extend(current[name])
    return tables


def _eligibility(paradigm, tables):
    eligible = {}
    for rows in tables.values():
        people = {r[0] for r in rows}
        if len(people) != 24:
            raise ValueError("Expected 24 participants per paradigm")
        counts = Counter((p, cue, site) for p, cue, site, _, _, _, a in rows if a <= 100)
        current = {
            f"{site}_{minimum}": sum(all(counts[p, cue, site] >= minimum for cue in _NAMES[paradigm]) for p in people)
            for site, minimum in product(_SITES[paradigm], (20, 35))
        }
        if eligible and eligible != current:
            raise ValueError("Inconsistent eligibility across windows")
        eligible = current
    return eligible


def _audit(paradigm, tables):
    counts = Counter()
    # Both list orders use exactly the same target and execution tables.
    for key, (spec, _) in design().items():
        if not key.startswith(paradigm + "-") or not key.endswith("-0"):
            continue
        for field, target in (("gold", spec), ("reverse_passed", paired_tasks.opposite(spec))):
            sql = paired_tasks.gold(target)
            counts[field] += int(all(paired_grade.correct(sql, spec, rows) for rows in tables.values()))
    if counts != Counter(gold=120):
        raise ValueError(f"Indistinguishable or wrong oddball targets for {paradigm}: {counts}")
    return dict(counts)


def convert(root, epochs):
    tables = {}
    summary = {}
    for paradigm in _SITES:
        data = _convert(root, paradigm)
        tables[paradigm] = data
        summary[paradigm] = {
            "matched_cells": 24 * 12,
            "rows_per_window": len(next(iter(data.values()))),
            "eligible": _eligibility(paradigm, data),
            "oracle": _audit(paradigm, data),
        }
    digest = task.fingerprint(tables)
    with epochs.open("x") as stream:
        json.dump({"tables": tables, "sha256": digest}, stream, allow_nan=False, separators=(",", ":"))
    return {"epochs_sha256": digest, "checks": summary}


def _load(epochs):
    payload = json.loads(epochs.read_bytes(), object_pairs_hook=task.unique_object)
    tables = payload["tables"]
    if task.fingerprint(tables) != payload["sha256"] or tables.keys() != _SITES.keys():
        raise ValueError("Unexpected local epoch tables")
    for paradigm, windows in _WINDOWS.items():
        if tables[paradigm].keys() != {name for name, _, _ in windows}:
            raise ValueError("Both windows required")
    return tables, payload["sha256"]


def score(answers, epochs, base=False):
    tables, digest = _load(epochs)
    arms = defaultdict(lambda: defaultdict(Counter))
    blocks = defaultdict(list)

    @lru_cache(maxsize=1024)
    def passed(paradigm, index, report, direction, sql):
        spec = design()[f"{paradigm}-{index}-{report}-{direction}-0"][0]
        return all(paired_grade.correct(sql, spec, rows) for rows in tables[paradigm].values())

    for row in program_run.verify(answers, requests(base)):
        if row["finish"] not in ("stop", "length") or not isinstance(row["text"], str):
            raise ValueError("Unexpected generation")
        paradigm, index, report, direction, order = row["id"].split("-")
        status = "length"
        if row["finish"] == "stop":
            sql = program_score._strip(row["text"])
            status = "miss"
            for label, d in (("ok", int(direction)), ("reverse", 1 - int(direction))):
                if passed(paradigm, index, report, d, sql):
                    status = label
                    break
        arm = row["arm"]
        spec = design()[row["id"]][0]
        kind = "person" if report == "person" else "cohort"
        # Alignment is relative to the desired subtraction, not the order in 'subtract b from a'.
        side = "aligned" if direction == order else "opposed"
        keys = {
            "all",
            paradigm,
            kind,
            report,
            f"{paradigm}_{kind}",
            f"{paradigm}_{report}",
            spec["summary"],
            f"minimum_{spec['minimum']}",
        }
        for key in keys | {side, f"{kind}_{side}"}:
            arms[arm][key].update([status, "requests"])
        block = blocks[arm, paradigm, index, report]
        block.append(status)
        if len(block) == 4:
            for key in keys:
                arms[arm][key].update(blocks=1, complete=int(block == ["ok"] * 4))
    with answers.open("rb") as stream:
        return {
            "answers_sha256": file_digest(stream, "sha256").hexdigest(),
            "epochs_sha256": digest,
            "eligible": {p: _eligibility(p, data) for p, data in tables.items()},
            "arms": arms,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=["freeze", "generate", "convert", "score"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--epochs", type=Path)
    parser.add_argument("--serving", type=Path)
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--base", action="store_true", help="Include the untuned arm first.")
    args = parser.parse_args()
    if args.op != "freeze" and freeze() != json.loads(LOCK.read_bytes()):
        raise ValueError("Oddball panel changed")
    if args.op == "generate":
        generate(args.serving, args.answers, args.base)
    else:
        if args.op == "convert":
            result = convert(args.root, args.epochs)
        elif args.op == "score":
            result = score(args.answers, args.epochs, args.base)
        else:
            result = freeze()
        sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
