"""Post-design overlap audit and classification controls. No model outputs needed."""

import json
import sys
from collections import Counter

from projects.eeg.lab import epoch_overlap, paired_study, paired_tasks


def _analyst(prompt):
    return prompt.split("\n\n", 1)[1].split("\nComplete list of stored condition names:", 1)[0]


def _features(text, spec):
    a, b = spec["first"], spec["second"]
    reverse = text.index(a) > text.index(b)
    x, y = (b, a) if reverse else (a, b)
    # Mask mentions using known entity spans. Preserve their order, never the desired direction.
    masked = text.replace(x, "labelone").replace(y, "labeltwo")
    return masked, spec | {"direction": "reverse" if reverse else "forward"}


def _grams(text):
    tokens = epoch_overlap.words(text)
    return set(zip(tokens, tokens[1:], tokens[2:], strict=False))


def analyze():
    paired_study.locked()
    cases = [
        (_analyst(text), spec) for name, (spec, text) in paired_study.design().items() if name.endswith("-aligned")
    ]
    audit = {}
    for split in ("train", "test"):
        # The two fits use identical questions once the inventories are removed.
        rows = [
            (_analyst(chat[0]["content"]), spec)
            for group, spec, chat in paired_tasks.examples("bare")
            if group == split
        ]
        known = {t for t, _ in rows}
        index = {_features(t, s)[0] for t, s in rows}
        grams = [(_grams(t), 0) for t in sorted(index)]
        matched = [epoch_overlap.nearest(_grams(_features(t, s)[0]), grams)[0] for t, s in cases]
        audit[split] = {
            "unique_analyst_questions": len(known),
            "exact": sum(t in known for t, _ in cases),
            "same_plan": sum(any(s == other for _, other in rows) for _, s in cases),
            "max_masked_trigram_jaccard": max(matched),
            "mean_nearest_masked_trigram_jaccard": sum(matched) / len(matched),
        }
        if split == "train":
            fields = ("direction", "metric", "summary", "report")
            training = [_features(t, s) for t, s in rows]
            classifiers = {field: epoch_overlap.classifier(training, field) for field in fields}
            control = Counter()
            for t, s in cases:
                text, expected = _features(t, s)
                matches = {field: predict(text) == expected[field] for field, predict in classifiers.items()}
                control.update(matches)
                control.update(joint=int(all(matches.values())), n=1)
            audit["classification_only"] = control
    return audit


if __name__ == "__main__":
    sys.stdout.write(json.dumps(analyze(), sort_keys=True, indent=2) + "\n")
