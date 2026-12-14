"""Fixed mention order with reversed subtraction semantics. Score model SQL only in offline isolation."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest
from itertools import product
from pathlib import Path

from projects.eeg.lab import ministral_confirm as confirm
from projects.eeg.lab import paired_grade, paired_study, paired_tasks, program_run, program_score, task

LOCK = Path(__file__).with_name("paired_language_lock.json")
_PHRASES = (
    ("Compute {a} minus {b}.", "Subtract {a} from {b}."),
    ("Start with {a} and take away {b}.", "Take {a} away from {b}."),
    ("For {a}, use {b} as the reference.", "Use {a} as the reference for {b}."),
    ("From {a}, subtract {b}.", "Let {a} be the amount subtracted from {b}."),
)


def _decoy(i):
    return f"Harbor {i + 1}"


@lru_cache
def design():
    cases = {}
    for i in range(32):
        # Each metric/summary stratum contains four person tasks and one of each cohort report.
        report = "person" if i % 8 < 4 else paired_tasks.REPORTS[i % 4]
        family = (i // 8 + i % 4) % 4
        spec = paired_study.design()[f"{i}-{report}-0-aligned"][0]
        a, b = spec["first"], spec["second"]
        details = (
            f"Use {spec['summary']} {spec['metric'].upper()} at {spec['channel']}. "
            f"Keep artifact <= {spec['limit']} and require {spec['minimum']} or more trials per condition."
        )
        if report != "person":
            details += " " + paired_tasks._FOLLOW[report][0]
        for order, extra, direction in product(range(2), repeat=3):
            labels = [b, a] if order else [a, b]
            if extra:
                labels.insert(1, _decoy(i))
            target = paired_tasks.opposite(spec) if direction else spec
            question = _PHRASES[family][direction].format(a=a, b=b) + " " + details
            prompt = paired_tasks.prompt(target, question, labels).replace(
                "first condition summary minus second condition summary",
                "the signed difference of the condition summaries as requested by the analyst",
            )
            cases[f"{i}-{order}-{extra}-{direction}"] = (target, prompt, family)
    return cases


@lru_cache
def tables(i, extra):
    original = paired_study.tables(i)
    if not extra:
        return original
    spec = design()[f"{i}-0-0-0"][0]
    return tuple(
        rows
        + [
            (person, _decoy(i), spec["channel"], t, 10.0, 40.0 + t, 0.0)
            for person in sorted({r[0] for r in rows})
            for t in range(1, spec["minimum"] + 1)
        ]
        for rows in original
    )


def requests(base=False):
    jobs = []
    if confirm.run.SEEDS[0] != 1042:
        raise ValueError("Generation seed changed")
    for arm in ("base", "varied") if base else ("varied",):
        for name, (_, text, _) in design().items():
            body = {
                "messages": [{"role": "user", "content": text}],
                "model": confirm.model.MODEL,
                "revision": confirm.model.REVISION,
                "max_new_tokens": 768,
                "seed": 1042,
                "temperature": 0.2,
                "top_k": 0,
                "top_p": 1.0,
                "do_sample": True,
            }
            jobs.append((program_run.key({"id": name}, arm, 1, body) | {"group": "sql"}, body))
    return jobs


def freeze():
    return {
        "tasks": task.fingerprint(design()),
        "tables": task.fingerprint([tables(i, extra) for i in range(32) for extra in range(2)]),
        "requests": task.fingerprint(requests(True)),
        "batch": confirm.BATCH,
    }


def locked():
    if freeze() != json.loads(LOCK.read_bytes()):
        raise ValueError("Language panel changed")


def generate(serving, answers, base=False):
    locked()
    digest = json.loads((serving / "checkpoint.json").read_bytes())["adapter"]["adapter_model.safetensors"]
    confirm.generate(serving / "adapter", answers, requests=requests(base), retrained_sha256=digest)


@lru_cache(maxsize=1024)
def _classify(i, extra, direction, sql):
    spec = design()[f"{i}-0-{extra}-{direction}"][0]
    for status, target in (("ok", spec), ("reverse", paired_tasks.opposite(spec))):
        if all(paired_grade.correct(sql, target, rows) for rows in tables(i, extra)):
            return status
    return "miss"


def score(answers, base=False):
    locked()
    arms = defaultdict(lambda: defaultdict(Counter))
    outcomes = defaultdict(dict)
    for row in program_run.verify(answers, requests(base)):
        if row["finish"] not in ("stop", "length") or not isinstance(row["text"], str):
            raise ValueError("Unexpected generation")
        arm, name = row["arm"], row["id"]
        i, order, extra, direction = map(int, name.split("-"))
        spec, _, family = design()[name]
        status = (
            "length"
            if row["finish"] == "length"
            else _classify(i, extra, direction, program_score._strip(row["text"]))
        )
        outcomes[arm][i, order, extra, direction] = status
        keys = {
            "all",
            spec["report"],
            "person" if spec["report"] == "person" else "cohort",
            f"phrase_{family}",
            "decoy" if extra else "no_decoy",
            "aligned" if order == direction else "opposed",
            "first_minus_second" if not direction else "second_minus_first",
        }
        for key in keys:
            arms[arm][key].update([status, "requests"])
    for arm, data in outcomes.items():
        for i in range(32):
            report = design()[f"{i}-0-0-0"][0]["report"]
            pairs = sum(
                all(data[i, order, extra, d] == "ok" for d in (0, 1)) for order, extra in product(range(2), repeat=2)
            )
            for key in {"all", report, "person" if report == "person" else "cohort"}:
                arms[arm][key].update(pairs=4, both_directions=pairs, blocks=1, complete=int(pairs == 4))
    with answers.open("rb") as stream:
        return {
            "sha256": file_digest(stream, "sha256").hexdigest(),
            "order_only_ceiling": {
                "requests": len(design()),
                "ok": len(design()) // 2,
                "both_directions": 0,
                "complete": 0,
            },
            "arms": arms,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=["freeze", "generate", "score"])
    parser.add_argument("--serving", type=Path)
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--base", action="store_true", help="Include the untuned arm before the adapter.")
    args = parser.parse_args()
    if args.op == "generate":
        generate(args.serving, args.answers, args.base)
    else:
        result = freeze() if args.op == "freeze" else score(args.answers, args.base)
        sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
