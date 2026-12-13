# Reproducing the planning study

The development study branches from `1564bb97`. Its inputs, weights and results stay separate from the three original training runs and their sealed evaluation. Read [the original design](PROTOCOL.md) and [the added sensitivity check](EXTENSION.md). Neither the participant set nor a recording from these panels is a training input.

## Regrade the exact trajectories

Use a full clone of this branch, Python 3.12 with the EEG package dependencies, and Docker. Set `KIT` to the absolute path of the private study packet. The saved input layout matters. It contains `original/serving`, `candidate/serving`, `cohorts/{synthetic,real,filtered}`, and `archives/{synthetic,real,filtered}`. Use a new output directory for each command. From the checkout root run

```bash
python -m projects.eeg.transfer_study.replay check "$KIT"
python -m projects.eeg.transfer_study.replay audit "$KIT" --output /tmp/plan-audit
```

The first command checks both model receipts against each frozen cohort. The second uses the pinned evaluator without network access. It verifies cohort and archive hashes, model aliases, paired seeds, tool grades and first standalone JSON submissions, then recomputes all tables and bootstrap intervals. This only requires CPU once the image is cached. On a Linux Docker host with one supported NVIDIA GPU, a full inference run instead uses

```bash
python -m projects.eeg.transfer_study.replay run "$KIT" --output /tmp/plan-gpu
```

This starts one vLLM container using the pinned image and both adapters, then runs the three local evaluators sequentially on its network namespace. The measured study used a protected Hugging Face Jobs H200 server and concurrent local evaluator containers. Scheduling can change sampled outputs. The local single-node run is a reproduction path and has not been verified end to end on a GPU. The checkout supplies both `halo/` and `scripts/` to override the image's older argument parser. Keep all archives and all unsuccessful trials. Only the original submission's replay command in [reproduction.md](../release/reproduction.md) targets the sealed data.

## Rebuild the inputs

Use the checkout as `ROOT`, the original three-adapter snapshot as `MODEL` and a new scratch directory as `DATA`. The study used MNE 1.13.2, NumPy 2.5.5 and SciPy 1.18.1 for the EDF conversion. Check versions before comparing binary files. From the checkout root run

```bash
export ROOT="$PWD" PYTHONPATH="$PWD"
python -m projects.eeg.halo.replay_fixed --model "$MODEL" --scratch "$DATA/synthetic" --fresh-seed 731216 --cross-prompts --check-only
cd "$DATA"
python -m projects.eeg.transfer_study.plan_train
python -m projects.eeg.transfer_study.fetch
python -m projects.eeg.transfer_study.real real
python -m projects.eeg.transfer_study.real filtered
python -m projects.eeg.transfer_study.isolation > rebuilt.json
```

Check `dataset_sha256`, `pairs_sha256`, overlap counts and the maximum word-set Jaccard against [isolation.json](isolation.json). The freeze also binds local paths and source metadata, so a regenerated freeze may differ. Use the original frozen inputs for exact archive replay. Compare the two sensitivity reports with [unfiltered.json](unfiltered.json) and [filtered.json](filtered.json). To calculate the reference coverage across every participant, add

```bash
python -m projects.eeg.transfer_study.fetch --all-baselines
python -m projects.eeg.transfer_study.coverage > coverage.json
```

The coverage calculation never calls the model. It crosses each subject with two regions, two minimums and two preprocessing options. Every rate uses the number of people, never the number of alternate analyses. Treat filtering as exploratory.

## Repeat training

See [the exact training configuration](training.yaml), [split hashes](inputs.json), [mask audit](eeg-preflight.json) and [checkpoint receipt](checkpoint.json). The candidate uses a fresh Qwen3-4B-Instruct-2507 base, revision `cdbee75f17c01a7cc42f958dc650907174af0554`. The 144 scripted episodes come from plan_train.py. The split assigns 16 distinct lineages to validation. Halo's max_steps takes precedence over the nominal epoch field. Each of 64 updates accumulates four examples. Only assistant turns contribute labels. No model generated the demonstrations.

In the Halo evaluator image pinned in [the replay protocol](../release/evidence/replay-protocol.json), mount the checkout at /work, export at /export, the pinned tokenizer snapshot at /tok and empty writable directories at /scratch and /checkpoints. From /work run

```bash
export PYTHONPATH=/work
python -m projects.eeg.halo.sft_preflight --export /export --tokenizer-dir /tok --contract-version v4 --validation-lineages 16 --output /scratch/eeg-dataset
python -m projects.eeg.halo.sft_worker --dataset /scratch/eeg-dataset --preflight-sha256 b9901a2dd3e39c54da91feb84abb5f2aebe8169405345c4fe9c8376f00f9408d --run-dir /scratch/eeg-sft --durable /checkpoints/seed-42 --seed 42 --steps 64 --save-every 64
```

A retrained checkpoint may have a different digest. Retain its own receipt and treat it as a replication. A hash mismatch should stop the archived study replay.

## General diagnostic

Follow the MMLU freeze instructions in [the release guide](../release/reproduction.md). With the same server aliases on loopback and the frozen directory in `MMLU_FREEZE`, use the same one-token test with the candidate receipt

```bash
python - <<'PY'
import os
from pathlib import Path
from projects.eeg.halo import forced_choice as test
from projects.eeg.transfer_study.report import CANDIDATE
test.RECEIPT = CANDIDATE
test.MODELS = ("eeg-base", "eeg-sft-" + CANDIDATE)
test.run(Path(os.environ["MMLU_FREEZE"]) / "mmlu.jsonl", "http://127.0.0.1:8000/v1", Path("choices.json"))
PY
```

This covers 100 fixed questions in four subjects and two choice orders. It cannot establish retention of instruction following, open-ended reasoning or general tool use.

## Data credit

Gerwin Schalk (2009), [EEG Motor Movement/Imagery Dataset, version 1.0.0](https://doi.org/10.13026/C28G6P), via [PhysioNet](https://physionet.org/content/eegmmidb/1.0.0/), [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/). The derived inputs use the first 60 seconds of R01 (eyes open) and R02 (eyes closed), as described in [MNE's run table](https://mne.tools/stable/generated/mne.datasets.eegbci.load_data.html). They retain the stored reference and use a subset of channels. See [original checksums](edf-sha256.txt) and the preprocessing code for modifications. No EDF originals are included in Git.

Schalk et al. (2004), BCI2000, a general-purpose brain-computer interface system, IEEE Transactions on Biomedical Engineering 51(6), 1034–1043. Pollard et al. (2026), [PhysioNet](https://doi.org/10.1038/s44360-026-00096-z).
