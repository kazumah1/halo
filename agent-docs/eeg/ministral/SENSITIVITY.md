# Additional checks on the Ministral submission

All four studies are supplementary. Keep the original model at the Hub root for the primary comparison.

| Question | Where to look |
|---|---|
| Does another training run give the same result? | [Repeated fits](REPEATS.md) |
| Is there a benefit from training on rejected alternatives? | [Preference optimization](PREFERENCE.md) |
| Can the original model use a different schema or return a grouped report? | [Two interface changes](TRANSFER.md) |
| Can a new model combine two operations never trained together? | [Per-trial analysis](EPOCHS.md) |

## Regrade without a GPU

Run from the submission checkout on Linux. The packets are separate from the original checkpoint and answers. Check the outside digest before extracting. Model responses are untrusted text. Use the offline container throughout. The judge wrapper creates its own container for the three repeats.

```bash
set -eu
DOC="$PWD/agent-docs/eeg/ministral"
WORK=$(mktemp -d)
KIT="$WORK/kit"
mkdir "$KIT"
IMAGE=public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
docker pull "$IMAGE"
(
  cd "$WORK"
  curl -fsSL https://huggingface.co/datasets/kazumah/halo-eeg-ministral/resolve/main/sensitivity-dataset.tar.gz -o sensitivity-dataset.tar.gz
  grep '  sensitivity-dataset.tar.gz$' "$DOC/sensitivity.sha256" | sha256sum -c -
  tar -xzf sensitivity-dataset.tar.gz -C "$KIT"
  cd "$KIT"
  sha256sum -c sensitivity-dataset.sha256
)
offline_grade() {
  docker run --rm --network none --platform linux/amd64 --memory 1850m --pids-limit 80 --cpus 2 \
    --read-only --cap-drop ALL --security-opt no-new-privileges --tmpfs /tmp:rw,nosuid,nodev,noexec,size=64m \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/work -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -w /work -v "$PWD/projects/eeg:/work/projects/eeg:ro" -v "$PWD/agent-docs/eeg:/work/agent-docs/eeg:ro" \
    -v "$KIT:/inputs:ro" --entrypoint python "$IMAGE" -m "$@"
}
offline_grade projects.eeg.lab.preference_study score /inputs/preference > "$WORK/preference-results.json"
offline_grade projects.eeg.lab.epoch_study score --answers /inputs/epoch/answers.jsonl > "$WORK/epoch-results.json"
offline_grade projects.eeg.lab.epoch_hosted /inputs/epoch/hosted.jsonl > "$WORK/epoch-hosted.json"
offline_grade projects.eeg.lab.epoch_inventory score /inputs/epoch/inventory.jsonl > "$WORK/epoch-inventory.json"
offline_grade projects.eeg.lab.epoch_inventory score /inputs/epoch/descending.jsonl --descending > "$WORK/epoch-descending.json"
offline_grade projects.eeg.lab.epoch_order /inputs/epoch/inventory.jsonl /inputs/epoch/descending.jsonl > "$WORK/epoch-order.json"
for mode in renamed summary; do
  offline_grade projects.eeg.lab.query_transfer score "$mode" "/inputs/transfer/$mode.jsonl" > "$WORK/$mode.json"
  offline_grade projects.eeg.lab.query_example score "$mode" "/inputs/demo/$mode.jsonl" > "$WORK/$mode-example.json"
done
for fit in retrain repeat2 repeat3; do
  python -m projects.eeg.lab.ministral_judge --answers "$KIT/$fit/answers.jsonl" > "$WORK/$fit.log"
  report=$(sed -n 's/^Full report: //p' "$WORK/$fit.log")
  case "$fit" in
    retrain) cp "$report" "$WORK/retrained.json" ;;
    *) cp "$report" "$WORK/$fit.json" ;;
  esac
done
for file in "$KIT"/reports/*.json; do
  name=$(basename "$file")
  cmp "$file" "$DOC/$name"
  cmp "$file" "$WORK/$name"
done
```

## Weights and new runs

To inspect model files as well, download [the separate model archive](https://huggingface.co/kazumah/halo-eeg-ministral/resolve/main/sensitivity-model.tar) to `$WORK`. Verify both downloads with `(cd "$WORK" && sha256sum -c "$DOC/sensitivity.sha256")`, extract the model tar into the same kit, and run `(cd "$KIT" && sha256sum -c sensitivity-model.sha256)`. Each training repeat includes its trainer state and completion receipt. Use [the original retrain command](README.md) to repeat those runs.

For the remaining commands use one H200 with the pinned Halo image, the checkout on `PYTHONPATH`, and the original adapter directory mounted read-only at `/adapter`. Use empty writable directories for outputs. Only trusted training code and pinned weights go here. Score the resulting text separately using the offline instructions. Keep the same file layout as the archive, omitting the comparisons against archived hashes for new outputs.

```bash
mkdir -p /scratch/extra/preference /scratch/extra/transfer /scratch/extra/demo
for op in fit sft half dpo; do
  python -m projects.eeg.lab.preference_fit "$op" /adapter /scratch/extra/preference
done
for mode in renamed summary; do
  python -m projects.eeg.lab.query_transfer generate "$mode" "/scratch/extra/transfer/$mode.jsonl" --adapter /adapter
  python -m projects.eeg.lab.query_example generate "$mode" "/scratch/extra/demo/$mode.jsonl" --adapter /adapter
done
```

For the trial-level fit start a fresh container with the [same tokenizer files](README.md) at `/tokenizer` and writable `/scratch` and `/checkpoints`. Keep the image's stock Halo trainer. The training script checks all assistant labels and the full tokenization digest before fitting.

```bash
python -m projects.eeg.lab.epoch_fit /tokenizer --train-with-preflight 43aa30b8161ce35e202256dd4e969f3325a5ae804c8f75f7b5286654cf4a5886
python -m projects.eeg.lab.epoch_study generate --answers /checkpoints/answers.jsonl --serving /checkpoints/seed-42/serving
```

For the separate label diagnostic, mount the archived `epoch/serving/adapter` directory at `/trial` and run `python -m projects.eeg.lab.epoch_inventory generate /scratch/inventory.jsonl --adapter /trial`. Repeat with a new output file and `--descending` for the order control. The hosted comparison uses archived responses to the synthetic prompts from `epoch_hosted.requests()`. Remote models can change. The free offline check uses those exact archived responses.

The data archive contains the negative pairs, independent prompts, instruction probes, per-trial demonstrations, evaluation tables and all generated responses. To regenerate training examples, run `python -m projects.eeg.lab.preference_study export` and `python -m projects.eeg.lab.epoch_study export`. All tables here are synthetic. No calls to a proprietary model service are needed.

To rebuild the [trial explorer](space/trials.html) from its archived answers, run the following commands with the extracted kit. This step reads only the questions, reference values, response text and verified grades.

```bash
python -m projects.eeg.lab.build_trials --answers "$KIT/epoch/answers.jsonl" --output "$WORK/trials.js"
cmp "$WORK/trials.js" "$DOC/space/trials.js"
```
