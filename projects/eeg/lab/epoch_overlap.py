"""Post-hoc text overlap and operation-only controls for the locked trial study."""

import json
import math
import re
import sys
from collections import Counter, defaultdict

from projects.eeg.lab import epoch_study, epoch_tasks


def words(text):
    return re.findall(r"[a-z0-9]+", text.casefold())


def nearest(query, index):
    """Ties retain the first generated demonstration."""

    def similarity(row):
        return len(query & row[0]) / len(query | row[0])

    match = max(index, key=similarity)
    return similarity(match), match[1]


def classifier(rows, field):
    """Multinomial naive Bayes, empirical priors, unit smoothing, training vocabulary only."""
    by_class = defaultdict(Counter)
    counts = Counter()
    vocabulary = set()
    for text, spec in rows:
        label = spec[field]
        counts[label] += 1
        tokens = words(text)
        vocabulary.update(tokens)
        by_class[label].update(tokens)
    denominators = {label: counter.total() + len(vocabulary) for label, counter in by_class.items()}

    def predict(text):
        tokens = [word for word in words(text) if word in vocabulary]

        def score(label):
            return math.log(counts[label]) + sum(
                math.log((by_class[label][word] + 1) / denominators[label]) for word in tokens
            )

        return max(sorted(by_class), key=score)

    return predict


def analyze():
    pairs, demos, _ = epoch_study.locked()
    queries = [spec for pair in pairs for spec in pair]
    report = {}
    for split in ("train", "test"):
        rows = []
        for group, spec, chat in demos:
            prefix, separator, question = chat[0]["content"].partition("\n\n")
            if not separator or prefix != epoch_tasks._RULES or not question:
                raise ValueError("Unexpected shared prompt")
            if group == split:
                rows.append((question, spec))
        index = [(set(words(text)), spec) for text, spec in rows]
        strings = {tuple(words(text)) for text, _ in rows}
        matches = [nearest(set(words(spec["question"])), index) for spec in queries]
        report["training" if split == "train" else "validation"] = {
            "examples": len(rows),
            "exact_tokens": sum(tuple(words(spec["question"])) in strings for spec in queries),
            "jaccard_at_least_0.8": sum(score >= 0.8 for score, _ in matches),
            "max_jaccard": max(score for score, _ in matches),
            "exact_plan": sum(
                any(other == {k: v for k, v in spec.items() if k != "question"} for _, other in rows)
                for spec in queries
            ),
        }
        if split == "train":
            metric = classifier(rows, "metric")
            summary = classifier(rows, "summary")
            result = defaultdict(lambda: Counter(n=0, nearest=0, independent=0))
            for spec, (_, neighbor) in zip(queries, matches, strict=True):
                target = spec["metric"], spec["summary"]
                block = result["_".join(target)]
                block["n"] += 1
                block["nearest"] += (neighbor["metric"], neighbor["summary"]) == target
                guess = metric(spec["question"]), summary(spec["question"])
                block["independent"] += guess == target
                block["independent_" + "_".join(guess)] += 1
            report["operations_only"] = dict(result)
    return report


if __name__ == "__main__":
    sys.stdout.write(json.dumps(analyze(), indent=2, sort_keys=True) + "\n")
