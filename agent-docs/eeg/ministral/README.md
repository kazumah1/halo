# Reproducing the Ministral 3B cohort query study

The [interactive article](https://huggingface.co/spaces/kazumah/halo-eeg-ministral) shows archived answers. The [primary test](../transfer-study/CONFIRM.md) was frozen after a [single-pass development study](../transfer-study/MINISTRAL_RESULTS.md). The [full result](../transfer-study/CONFIRM_RESULTS.md) includes a later [instruction-following test](../transfer-study/INSTRUCTIONS.md). Both studies kept the [same adapter](checkpoint.json).

## Generate and grade

From the submitted checkout root use Python 3.12, Linux x86-64, Docker with NVIDIA support, one H200 and writable temporary storage. The host wrappers use the standard library. Docker supplies the pinned public Halo image. The submitted checkout contains our task and runs both models. The original upstream checkout predates this task. Anonymous downloads require the release repositories to be public.

```bash
python -m projects.eeg.lab.ministral_judge
```

This downloads the [adapter](https://huggingface.co/kazumah/halo-eeg-ministral) and checks both files against the [lock](../transfer-study/confirm-lock.json). To use a local copy instead add `--local-adapter /path/to/adapter`. The GPU worker fetches the pinned base, regenerates the locked requests and saves text from the base, base with a worked example and trained model. It never executes SQL. The host then launches a disposable, offline, read-only grading container with CPU, process and memory limits. Only this step executes generated queries on synthetic tables. Keep generated text away from production databases.

Read the printed directory for `answers.jsonl` and `report.json`. Compare to the [reference report](../transfer-study/results/confirm.json). The parser ran once on 32 pairs. The summary repeats each deterministic result three times for alignment. Model sampling may vary. Original generation ran on Hugging Face Jobs and grading ran separately. We have no combined host duration.

## Check the archive without GPU inference

From the same checkout, download the saved model answers from the [dataset](https://huggingface.co/datasets/kazumah/halo-eeg-ministral). The Docker image can be cached in advance. The file lists for the [data](dataset.sha256), [model](model.sha256) and [Space](space.sha256) use paths relative to each repository.

```bash
curl -fLsS https://huggingface.co/datasets/kazumah/halo-eeg-ministral/resolve/main/answers.jsonl -o answers.jsonl
grep '  answers.jsonl$' agent-docs/eeg/ministral/dataset.sha256 | sha256sum -c -
python -m projects.eeg.lab.ministral_judge --answers answers.jsonl
```

The 864 saved outputs must reproduce the reference report byte for byte. The 288 follow-up responses are in `followup.jsonl`. Inside the pinned image with the checkout as working directory, run `python -m projects.eeg.lab.ministral_instructions score /path/to/followup.jsonl` and compare with [the follow-up report](../transfer-study/results/instructions.json). The [development replay](../transfer-study/INDEPENDENT_REPLAY.md) is separate.

## Repeat training

```bash
python -m projects.eeg.lab.ministral_retrain --check-only
python -m projects.eeg.lab.ministral_retrain
```

The first command needs only CPU and the seven pinned tokenizer files. For offline checks add `--tokenizer /path/to/cached/files` and cache the image. The second command also checks the corpus before starting [Halo SFT](../../../examples/sft/ministral3/ministral-3b-eeg.yaml). It uses the same [training worker and preflight](../transfer-study/MINISTRAL.md) as the original run. The 229.8 seconds measured in the trainer exclude setup, downloads and evaluation.

To evaluate your own trusted rerun, append `/seed-42` to the printed output directory.

```bash
python -m projects.eeg.lab.ministral_judge --retrained /path/to/output/seed-42
```

This separately labeled path checks the completion receipt, trainer state, base revision, recipe, preflight, seed, step, adapter configuration and weights digest. The new weights can differ from the released bytes. The receipt checks consistency, not authorship. Keep the copied `retrained.json` with that report. The default command always requires the published weights.

We subsequently ran a [one-pass comparison with Claude and GPT](HOSTED.md). Its inputs, archived responses and results have a separate offline replay.

[Additional experiments and offline scoring](SENSITIVITY.md) cover same-seed training repeats, preference optimization, changed interfaces and per-trial analysis.
