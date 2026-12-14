"""Audit new prompts without reading any candidate responses."""

import json
import re
import sys
from collections import Counter
from statistics import mean

from projects.eeg.lab import epoch_overlap, paired_overlap, unified_fit, unified_panel


def features(text, spec):
    # Exact case-sensitive labels as spans, so that 'net' cannot match part of a different word.
    pattern = r"\b(?:" + "|".join(re.escape(spec[k]) for k in ("first", "second")) + r")\b"
    labels = re.findall(pattern, text)
    if set(labels) != {spec["first"], spec["second"]}:
        raise ValueError("Expected both labels")
    masked = re.sub(pattern, lambda m: "labelone" if m.group() == labels[0] else "labeltwo", text)
    return masked, spec | {"direction": labels[0] == spec["first"]}


def analyze():
    cases = [(paired_overlap._analyst(t), s) for key, (s, t) in unified_panel.design().items() if key.endswith("-2")]
    out = {"analyst_questions": len(cases)}
    for split in ("train", "test"):
        items = [(chat[0]["content"], s) for part, s, chat in unified_fit.examples() if part == split]
        rows = [(paired_overlap._analyst(t), s) for t, s in items if s["report"] != "other"]
        known = {t for t, _ in rows}
        training = [features(t, s) for t, s in rows]
        index = [(paired_overlap._grams(t), s) for t, s in training]
        queries = [features(t, s) for t, s in cases]
        matches = [epoch_overlap.nearest(paired_overlap._grams(t), index) for t, _ in queries]
        fields = ("direction", "metric", "summary", "report", "channel", "limit", "minimum")
        out[split] = {
            "rows": len(items),
            "distinct_prompts": len({t for t, _ in items}),
            "distinct_analyst_questions": len(known),
            "exact": sum(t in known for t, _ in cases),
            "same_plan": sum(any(all(s[k] == other[k] for k in fields) for _, other in training) for _, s in queries),
            "max_trigram_jaccard": max(x for x, _ in matches),
            "mean_nearest_trigram_jaccard": mean(x for x, _ in matches),
        }
        if split == "train":
            classifiers = {k: epoch_overlap.classifier(training, k) for k in fields[:4]}
            scores = Counter()
            for (t, s), (_, neighbor) in zip(queries, matches, strict=True):
                flags = {k: predict(t) == s[k] for k, predict in classifiers.items()}
                scores.update(flags)
                scores.update(
                    joint=int(all(flags.values())), nearest_direction=int(neighbor["direction"] == s["direction"])
                )
            out["classification_only"] = scores
    return out


if __name__ == "__main__":
    sys.stdout.write(json.dumps(analyze(), sort_keys=True, indent=2) + "\n")
