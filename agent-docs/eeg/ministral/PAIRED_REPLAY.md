# Reproduce the additional paired experiment

This private research branch keeps the locked submission unchanged. Its data and adapter archives are separate. The [protocol](PAIRED.md) and [transfer controls](PAIRED_TRANSFER.md) distinguish new scenarios from diagnostics that reuse existing materials.

## Rescore saved responses on CPU

Use this checkout, Docker on Linux x86-64 and the saved review folder. The CPU replay needs only the compressed data file. Store the archive in an otherwise empty directory so that Docker sees no unrelated files. The code checks the exact archive digest before reading any model responses. Run the commands from the repository root.

```bash
image=public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
docker pull "$image"
mkdir -p replay-input
cp /path/to/paired-data.tar.gz replay-input/
docker run --rm --platform linux/amd64 --network none --read-only \
  --memory 3400m --cpus 3 --pids-limit 100 --cap-drop ALL \
  --security-opt no-new-privileges --tmpfs /tmp:rw,nosuid,nodev,noexec,size=160m \
  -e PYTHONPATH=/work -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
  -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  -v "$PWD:/work:ro" -v "$PWD/replay-input:/inputs:ro" -w /work \
  --entrypoint python "$image" -m projects.eeg.lab.paired_replay \
  /inputs/paired-data.tar.gz > paired-replay.json
```

The default run recomputes the 7,040 synthetic responses and the 1,024 fixed-mention controls. It compares each primary pass/fail and reversal label with the archive. To include the other tasks, add read-only volume arguments `-v /path/to/motor:/motor:ro -v /path/to/oddballs:/oddballs:ro` before `--entrypoint`, and `--motor /motor --erp /oddballs` after the archive path. Use the original, locally verified [motor](../transfer-study/MOTOR.md) and [oddball](../transfer-study/EXTERNAL_ERP.md) files. The motor option also runs the original trial and general checks. Waveform arrays and participant measurements are absent from the archives. Filter roundoff can change table hashes across architectures. Compare counts and decisions in that case.

## Refit or generate

Use a fresh instance of the same public image with one H200 for each fit, stock Halo in /workspace, this checkout first on PYTHONPATH, fresh writable /scratch and /checkpoints, and access to the pinned base model. Mount the seven model files named in the archived state/preflight.json under /tokenizer. Select either balanced or bare. Each fit starts from the same base model.

```bash
policy=balanced
# The original state/preflight.json comes from the verified model archive.
preflight=$(sha256sum "/models/$policy/state/preflight.json" | cut -d' ' -f1)
python -m projects.eeg.lab.paired_fit /tokenizer "$policy" --train-with-preflight "$preflight"
```

Each run uses the existing [Halo recipe](../../../examples/sft/ministral3/ministral-3b-eeg.yaml) and produces a receipt and weights in /checkpoints/seed-42/serving. The training input is deterministic. Use `python -m projects.eeg.lab.paired_study export --policy balanced` or substitute `bare` to inspect the unprocessed examples. The data archive includes both training and validation. Each line stores a split, the task parameters and a conversation.

To regenerate from an archived adapter use an empty writable output directory and the appropriate mounted serving folder. These commands only generate text. Never pass model-generated programs directly to a shell or database.

```bash
serving=/models/balanced/serving
python -m projects.eeg.lab.paired_study generate --serving "$serving" --answers /output/answers.jsonl
python -m projects.eeg.lab.paired_language generate --serving "$serving" --answers /output/language.jsonl
python -m projects.eeg.lab.paired_oddball generate --serving "$serving" --answers /output/oddball.jsonl
python -m projects.eeg.lab.paired_transfer generate --serving "$serving" --root /output
```

Repeat for bare. For previous, add `--previous` to paired_study and paired_transfer and `--base` to paired_language and paired_oddball. The previous transfer run reuses the three 64-response trial logs archived under transfer/previous/results. The [original trial work](EPOCHS.md) documents those weights. This replay verifies archived inference. A retrain and a new generation can produce different bytes or scores.

## Reproduce the language follow-up

The default CPU replay also scores the 2,384 responses in [the follow-up](PAIRED_SYNTAX.md). To refit, use a fresh image and scratch directories as above. This recipe changes only the wording.

```bash
preflight=$(sha256sum /models/syntax/state/preflight.json | cut -d' ' -f1)
python -m projects.eeg.lab.paired_syntax_fit /tokenizer --train-with-preflight "$preflight"
python -m projects.eeg.lab.paired_syntax generate --root /output --serving /checkpoints/seed-42/serving
python -m projects.eeg.lab.paired_syntax generate --control --root /output --serving /models/balanced/serving
```

## Reproduce the mixed fit

The [mixed experiment](PAIRED_CONTEXT.md) uses the same image, tokenizer and recipe. Use clean directories as above.

```bash
preflight=$(sha256sum /models/context/state/preflight.json | cut -d' ' -f1)
python -m projects.eeg.lab.paired_context_fit /tokenizer --train-with-preflight "$preflight"
python -m projects.eeg.lab.paired_context generate --base --serving /checkpoints/seed-42/serving --answers /output/context.jsonl
for arm in syntax balanced
do
  python -m projects.eeg.lab.paired_context generate --serving "/models/$arm/serving" --answers "/output/$arm.jsonl"
done
```

For the extra recording and regression checks run paired_transfer and paired_oddball as above for each of syntax and context, with a separate output folder per model. The flag `--base` on paired_context includes untuned general probes only. Scoring does not depend on Hub access or a running model.

## Reproduce the shared test

The [common panel](PAIRED_JOINT.md) adds 4,608 responses to the default CPU replay. The archived model folders contain the adapters for this command. The previous arm also generates the untuned answers. Each run starts with a fresh process and uses the same sampling seeds.

```bash
for arm in previous bare balanced syntax context
do
  python -m projects.eeg.lab.paired_joint generate --arm "$arm" --serving "/models/$arm/serving" --root /output
done
```

The CPU command above runs the grader on all archived responses. To inspect only the joint test with newly generated files, mount the output directory read-only at /inputs in that same isolated container and run `python -m projects.eeg.lab.paired_joint score --root /inputs` there. The joint summary records which seeds passed each scenario for the offline viewer.

## Check the delivered adapters against their training messages

Place the two archives and contents.json from the private review folder together. From this branch in the Halo image, use the following command with that folder mounted read-only at /review.

```bash
python -m projects.eeg.lab.paired_inventory /review
```

This checks the pinned archive hashes, membership and file digests, then links each step-256 adapter and its recipe to the saved receipt. It reconstructs the exact serialized conversations in order for both splits from each archived dataset and compares them to Halo's preflight hashes. This verifies integrity and matching inputs. Testing retraining variance requires additional fits.
