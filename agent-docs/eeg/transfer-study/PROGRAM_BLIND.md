# Can the analyst work directly with named EEG measurements?

A prospective follow-up to the [SQL study](PROGRAM.md) asks for reports using the literal labels researchers might find in a table. A condition can be called `unexpected` and a feature can be called `300-500ms`. No key maps those names to arbitrary codes. Only the question goes into the analyst message. The scoring metadata and both synthetic tables stay hidden.

The authoring agent had context about the first SQL study's transfer failure. It wrote these requests separately, using the original holdout and scoring interface, without seeing follow-up training examples or follow-up outputs. The generator and 96 requests were frozen before follow-up inference. This is a new test prompted by a known failure. It does not retroactively make the original study blind.

## What changes within a pair

Each of four study settings contributes three condition contrasts. Each contrast occurs in four pairs. Within a pair, change just one instruction and keep both databases identical.

| Setting | Example condition pair | Measurement |
| --- | --- | --- |
| Sentence completion | expected, unexpected | Mean voltage by time window |
| Face perception | upright, inverted | Component voltage |
| Working memory | load_1, load_3 | Frequency band power in dB |
| Response monitoring | error, correct | Voltage by response window |

Twelve pairs reverse the contrast, twelve exchange a single electrode, twelve change the measurement, and twelve change the minimum trial count. There are 16 pairs each with one, two and three electrodes. Six writing patterns range from lab notes to prose requests. In the frozen panel each edit changes at least two people's reference rows in **each** of its two synthetic databases. This check uses the decimal calculation without executing generated SQL.

Use the original SQL criterion. A pair passes only if both queries return the required report for every person on both databases. Count 48 pairs per repetition. Group repetitions of each pair together for uncertainty. The task still uses one schema and one family of contrasts. The generated values have no physiological interpretation. The study labels provide realistic vocabulary and do not establish performance on recordings from those studies.

## Verify the panel

From the repository root with Python 3.12, run the following before inference.

```sh
python - <<'PY'
import hashlib
import json
from projects.eeg.lab.program_blind import cases

rows = list(cases(485316))
data = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
print(len(rows), hashlib.sha256(data).hexdigest())
PY
```

Expected output is `96 d1157116b454c6f02af00d28743ec7ea53aebd27bccdafa44d8a1c1f9921f605`. The generator file SHA-256 is `d42263420b8ce8ef67cbb8a954a33dbba0fbe793a7b2515a12e878a666a03e88`. A different seed changes the selected electrodes, measurement, margins, trial requirements and table values while reusing the vocabulary and writing patterns. A new seed alone cannot test transfer to new language.
