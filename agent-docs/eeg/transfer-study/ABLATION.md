# Training without insufficient counts

Does showing the model when to withhold a measurement improve its handling of low counts? The [paired control](../../../projects/eeg/lab/ablation.py) starts from the same 1,024 synthetic training requests. In each required cell below its requested minimum it sets the usable count to that minimum, which qualifies. It preserves row order, distractors, values, questions, plans and checklist assignments. It then recomputes the failed rows, difference and decision.

The generator changes 412 counts across 312 training examples. Those examples now require 121 higher, 135 lower and 56 within-margin decisions. The other 712 examples and all 64 validation examples stay identical. Nineteen validation examples still require withholding a measurement.

Compare the two training conditions with the same base, seed, update budget, example order and decoding settings. Report exact answers separately for usable and insufficient requests. Check both missed failures and refusals on usable inputs. An increase in correct refusals could come at the cost of reporting fewer valid measurements.

The control retains below-minimum distractors, written quality rules and examples at the tolerance boundary. It increases the prevalence of exact-minimum counts, numerical answers and arithmetic practice. The number of supervised tokens can change. A difference between these training conditions would capture their combined effects.

## Reproduction

Run the generator with a new output directory. Set `FIXED` to the directory with the frozen panel manifest and inputs.

```bash
python -m projects.eeg.lab.ablation "$OUT"
python - "$FIXED" <<'PY'
import json
import sys
from pathlib import Path
from projects.eeg.lab import ablation, overlap

print(json.dumps(overlap.audit(Path(sys.argv[1]), source=ablation.examples), indent=2))
PY
```

| File | SHA-256 |
| --- | --- |
| train.jsonl | `782ff843b188b18d1447859a49dac8434fb73fd6ad77c77db7c8a77b055f99e4` |
| validation.jsonl | `17b44938eebdfd8de9334c745114a549851dc717bcce2cf017c98625dd28e678` |

The [overlap check](../../../projects/eeg/lab/overlap.py) covers 384 table requests in the unseen, resting, visual, auditory and two motor panels. It excludes the two plan-only controls. No evaluation question, table or exact plan matched either regenerated split. The highest word-set Jaccard similarity to training was 0.404 and the highest row-set similarity was 0.0435. These checks cannot rule out pretraining exposure. Within development data, 57 of the 64 validation questions reached a word-set similarity of at least 0.8 to training. Both splits use the same question templates.
