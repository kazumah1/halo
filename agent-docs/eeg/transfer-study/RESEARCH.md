# Supplementary experiments

Start with the [judge command](JUDGE.md) to reproduce the main result. The extra checkpoints answer different research questions. Keep them separate from the tool adapter.

## Restore the study files

Use Bash in the submission checkout after public release. Verify the outside archives before extracting and the contents before grading. The LEMON archive is also available directly through the judge command. Its independent manifest is [here](lemon.sha256).

```bash
set -eu
DOC="$PWD/agent-docs/eeg/transfer-study"
WORK="$(mktemp -d)"
KIT="$WORK/kit"
mkdir "$KIT"
export KIT
HF=https://huggingface.co
REPO=kazumah/halo-eeg-alpha/resolve/main
(
  cd "$WORK"
  curl -fsSL "$HF/$REPO/research-model.tar" -o research-model.tar
  for name in research-dataset.tar.gz lemon.tar.gz
  do
    curl -fsSL "$HF/datasets/$REPO/$name" -o "$name"
  done
  sha256sum -c "$DOC/research.sha256"
  tar -xf research-model.tar -C "$KIT"
  tar -xzf research-dataset.tar.gz -C "$KIT"
  cd "$KIT"
  for group in direct native program varied
  do
    sha256sum -c "$DOC/$group.sha256"
  done
)
```

| Question | Results | Replay |
|---|---|---|
| Can the same model handle an independent source of resting EEG? | [MPI-LEMON](LEMON.md) | [H200 or archive](JUDGE.md) |
| Does a larger hosted model make the same tool mistakes? | [GPT-5.4](NATIVE_COMPARE.md) | [Saved conversations](NATIVE_SCORE.md) under `native/{panel}-{pass}` |
| Can a different 4B adapter calculate without tools? | [Direct answers](DIRECT_RESULTS.md) | [Regrade](DIRECT_REPRODUCE.md) |
| Can it write reusable SQL instead? | [First query study](PROGRAM_RESULTS.md) | [Regrade](PROGRAM_REPRODUCE.md) |
| What if names in the database change? | [Follow-up results](VARIED_RESULTS.md) | [Regrade](VARIED_REPRODUCE.md) |
| Do the rules work across writing styles? | [Independent wording](NOTES_RESULTS.md) | [Regrade](INDEPENDENT_REPLAY.md) |
| Can it combine settings never seen together? | [Complementary training sets](PARITY.md) | [Separate packets and offline replay](PARITY_REPLAY.md) |
| Can another backbone learn this template? | [Ministral 3B](MINISTRAL_RESULTS.md) | [Regrade](INDEPENDENT_REPLAY.md) |

The dataset contains requests, completions, training exports and measured input tables. The model archive contains four additional adapters under `candidate`, `control/candidate`, `program/candidate` and `varied/candidate`, including the training documents required to check their identities. A base or hosted response is an observation. It does not imply hosted weights are included or that a provider will reproduce identical text. No API key or paid service is needed to regrade.

The [visual and auditory](EXTERNAL_ERP.md) and [motor](MOTOR.md) notes identify the source recordings, processing steps and limits of comparison. Only synthetic conversations and tool observations were sent to OpenRouter. SQL responses are inert text. Never run them on your own database.
