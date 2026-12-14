"""Direct analysis of tabulated EEG summaries. The model receives no reference values or tools."""

import json
from decimal import Decimal, InvalidOperation
from hashlib import sha256

PLAN = ("first", "second", "sites", "feature", "minimum", "margin")
FIELDS = (*PLAN, "failed", "difference", "decision")
SYSTEM = """Follow the analyst's request using the EEG summary table. Return only a JSON object with these keys:
first and second: exact condition strings for the requested subtraction (first minus second).
sites: array of requested electrode names. feature: exact table feature string.
minimum: required usable count per selected row. margin: nonnegative tolerance in measurement units.
failed: array of ALL selected integer row IDs where n < minimum, empty if none. Other rows never count.
difference: null if any selected row fails, else mean(first values) minus mean(second values) across requested sites with equal site weights. Do not round.
decision: "insufficient" if failed is nonempty, else "higher" when difference > margin, "lower" when difference < -margin, otherwise "within". No additional keys."""
CHECK = """ Before answering, check the reference direction, feature, and sites. Locate one row per site per condition. Check each count for those rows alone, including equality. Check the sign and both tolerance boundaries."""
COLUMNS = ("condition", "site", "feature", "n", "value")


def encode(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def fingerprint(data):
    return sha256(encode(data).encode()).hexdigest()


def messages(case, layout="table", checklist=False):
    rows = [dict(id=i, **{k: row[k] for k in COLUMNS}) for i, row in enumerate(case["rows"], 1)]
    if layout == "table":
        table = "\n".join([" | ".join(rows[0]), *(" | ".join(map(str, row.values())) for row in rows)])
    elif layout == "json":
        table = encode([{k: row[k] for k in ("id", "feature", "site", "value", "condition", "n")} for row in rows])
    else:
        raise ValueError("Unknown input representation")
    return [
        {"role": "system", "content": SYSTEM + (CHECK if checklist else "")},
        {"role": "user", "content": case["question"] + "\n\n" + table},
    ]


def number(x):
    if type(x) not in (int, float, Decimal) or not Decimal(str(x)).is_finite():
        raise ValueError("Expected a finite number")
    return Decimal(str(x))


def solve(rows, plan):
    a, b = plan["first"], plan["second"]
    sites = plan["sites"]
    m = plan["minimum"]
    margin = number(plan["margin"])
    if (
        not isinstance(sites, list)
        or not sites
        or len(set(sites)) != len(sites)
        or a == b
        or type(m) is not int
        or m < 1
        or margin < 0
    ):
        raise ValueError("Invalid plan")
    failed = []
    total = Decimal(0)
    for sign, condition in ((1, a), (-1, b)):
        for site in sites:
            matches = [
                (i, r)
                for i, r in enumerate(rows, 1)
                if (r["condition"], r["site"], r["feature"]) == (condition, site, plan["feature"])
            ]
            if len(matches) != 1:
                raise ValueError("Each requested measurement must be unique")
            i, row = matches[0]
            if type(row["n"]) is not int or row["n"] < 0:
                raise ValueError("Invalid usable count")
            if row["n"] < m:
                failed.append(i)
                if row["n"] == 0 and row["value"] is None:
                    continue
            total += sign * number(row["value"])
    diff = total / len(sites)
    decision = "higher" if diff > margin else "lower" if diff < -margin else "within"
    return {k: plan[k] for k in PLAN} | {
        "failed": sorted(failed),
        "difference": None if failed else float(diff),
        "decision": "insufficient" if failed else decision,
    }


def unique_object(pairs):
    item = dict(pairs)
    if len(item) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return item


def grade(case, text):
    target = solve(case["rows"], case)
    metrics = dict.fromkeys(("schema", "plan", "qc", "difference", "decision", "solve"), False)
    try:
        out = json.loads(text, object_pairs_hook=unique_object, parse_float=Decimal)
        if not isinstance(out, dict) or set(out) != set(FIELDS):
            return metrics
        if not isinstance(out["failed"], list) or any(type(i) is not int for i in out["failed"]):
            return metrics
        if not isinstance(out["sites"], list) or any(type(i) is not str for i in out["sites"]):
            return metrics
        if type(out["minimum"]) is not int or any(
            type(out[k]) is not str for k in ("first", "second", "feature", "decision")
        ):
            return metrics
        if (
            number(out["margin"]) < 0
            or out["minimum"] < 1
            or out["decision"] not in ("higher", "lower", "within", "insufficient")
            or not out["sites"]
            or len(set(out["sites"])) != len(out["sites"])
            or len(set(out["failed"])) != len(out["failed"])
            or any(i < 1 or i > len(case["rows"]) for i in out["failed"])
        ):
            return metrics
        target["margin"] = number(target["margin"])
        if target["difference"] is not None:
            target["difference"] = number(target["difference"])
        if out["difference"] is not None:
            number(out["difference"])
        metrics["schema"] = True
        metrics["plan"] = all(out[k] == target[k] for k in PLAN if k != "sites") and sorted(out["sites"]) == sorted(
            target["sites"]
        )
        metrics["qc"] = sorted(out["failed"]) == target["failed"]
        metrics["difference"] = out["difference"] == target["difference"]
        metrics["decision"] = out["decision"] == target["decision"]
        metrics["solve"] = all(metrics[k] for k in ("plan", "qc", "difference", "decision"))
    except (ValueError, TypeError, RecursionError, InvalidOperation):
        pass
    return metrics
