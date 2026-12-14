# EEG summary table holdout

The [generator](../../../projects/eeg/lab/holdout.py) tests whether an analyst can turn a request and a table into a signed contrast or a justified refusal. Each seed produces 72 synthetic tables and two requests per table. The model sees only the question and the shuffled rows, plus the same interface instructions for every model. Start each request with an empty history.

| Family | Requested measurement | Change in eight pairs |
| --- | --- | --- |
| ERP | P3 mean amplitude at Cz and Pz from 300 to 600 ms | Reverse the target and standard contrast |
| Resting alpha | Power at O1 and O2 with eyes open minus eyes closed | Switch between 8–10 Hz and 10–12 Hz |
| Motor mu | Power at C3 and C4 from 8 to 13 Hz | Reverse the left and right cue contrast |

In each family another eight pairs raise the minimum usable count. One of the four required rows then falls short. The remaining eight pairs change the tolerance while keeping the measured difference fixed. Each family has 12 requests per decision by construction. The generator includes differences exactly at the tolerance and 0.05 units to either side. Two requests in a pair can share the same decision, including when both have too few observations.

## Reference calculation

Each table crosses two coded conditions, three sites and two features. Use the condition key in the request. Keep only the requested feature and sites. Report the original one-based positions of all required rows below the minimum. A count equal to the minimum qualifies. If any required row fails, return a null difference and `insufficient`.

Otherwise subtract the second condition from the first at each site and average the two differences equally, regardless of the number of usable observations. Keep the exact mean through classification. A difference strictly above the margin gives `higher`, one strictly below its negative gives `lower`, and both boundaries count as `within`. The [CPU tests](../../../tests/cpu/eeg/test_lab_holdout.py) cross-check the decimal references with integer arithmetic.

## Frozen input

Seed `672041` produces 144 unique requests and 72 distinct tables. The full file includes the hidden answers. Rebuild its 202,038 bytes and check SHA-256 `0743266cd6e98e7091e6046fd2bbefd4873fcc03dd9f48d0b5fc86a63dd48c98` from the repository root.

```bash
python - <<'PY'
import hashlib
import json
from projects.eeg.lab.holdout import cases

data = b"".join(
    (json.dumps(item, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()
    for item in cases(672041)
)
print(len(data), hashlib.sha256(data).hexdigest())
PY
```

## Scope and reuse

A separate coding agent wrote the questions and reference calculation from the shared task specification without inspecting the new training generator or running a model. The evaluation and training designers shared the schema and the reserved combinations. This separation provides no external human validation. Check the actual training data for overlap and freeze the evaluation seed and code before inference. Keep the task IDs, pair IDs and reference fields out of model inputs.

Treat each table as one paired observation. Sampling the same table again tests decoding variability. A fresh generator seed changes codes, measurements and assignments but reuses six question patterns. New seeds alone cannot establish transfer to unfamiliar analyst language.

The numbers are constructed for boundary and quality checks. They do not estimate the distribution of effects in people. The motor task averages across hemispheres and compares cue conditions. It cannot establish left–right scalp asymmetry. These tasks start with summaries and give no evidence of waveform processing or clinical validity.
