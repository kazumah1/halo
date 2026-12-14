# Reproducing the planning study

The development study branches from `1564bb97`. Its inputs, weights and results stay separate from the three original training runs and their sealed evaluation. Read [the original design](PROTOCOL.md), [the added sensitivity check](EXTENSION.md) and [the balanced stress test](BALANCED.md). Neither the participant set nor a recording from these panels is a training input.

## Regrade the exact trajectories

Use a full clone of this branch, Python 3.12 with the EEG package dependencies, and Docker. Start with the [single-panel audit](JUDGE.md) and set `KIT` to the absolute path of its extracted inputs directory. The saved input layout matters. It contains `original/serving`, `candidate/serving`, `cohorts/{synthetic,real,filtered,balanced}`, and `archives/{synthetic,real,filtered,balanced}`. Use a new output directory for each command. From the checkout root run

```bash
python -m projects.eeg.transfer_study.replay check "$KIT"
python -m projects.eeg.transfer_study.replay audit "$KIT" --output /tmp/plan-audit
```

The first command checks both model receipts against each frozen cohort. The second uses the pinned evaluator without network access. It verifies cohort and archive hashes, model aliases, paired seeds, tool grades and first standalone JSON submissions, then recomputes all tables and bootstrap intervals. This only requires CPU once the image is cached. On a Linux Docker host with one supported NVIDIA GPU, a full inference run instead uses

```bash
python -m projects.eeg.transfer_study.replay run "$KIT" --output /tmp/plan-gpu
```

This starts one vLLM container using the pinned image and both adapters, then runs the four local evaluators sequentially on its network namespace. The measured study used a protected Hugging Face Jobs H200 server and concurrent local evaluator containers. Scheduling can change sampled outputs. The local single-node run is a reproduction path and has not been verified end to end on a GPU. The checkout supplies both `halo/` and `scripts/` to override the image's older argument parser. Keep all archives and all unsuccessful trials. Only the original submission's replay command in [reproduction.md](../release/reproduction.md) targets the sealed data.

## Rebuild the inputs

Use the checkout as `ROOT`, the original three-adapter snapshot as `MODEL` and a new scratch directory as `DATA`. The study used MNE 1.13.2, NumPy 2.5.5 and SciPy 1.18.1 for the EDF conversion. Check versions before comparing binary files. From the checkout root run

```bash
export ROOT="$PWD" PYTHONPATH="$PWD"
python -m projects.eeg.halo.replay_fixed --model "$MODEL" --scratch "$DATA/synthetic" --fresh-seed 731216 --cross-prompts --check-only
cd "$DATA"
python -m projects.eeg.transfer_study.plan_train
python -m projects.eeg.transfer_study.fetch --all-baselines
python -m projects.eeg.transfer_study.real real
python -m projects.eeg.transfer_study.real filtered
python -m projects.eeg.transfer_study.coverage > coverage.json
python -m projects.eeg.transfer_study.balanced
python -m projects.eeg.transfer_study.isolation > rebuilt.json
```

Check `dataset_sha256`, `pairs_sha256`, overlap counts and the maximum word-set Jaccard against [isolation.json](isolation.json). The freeze also binds local paths and source metadata, so a regenerated freeze may differ. Use the original frozen inputs for exact archive replay. Compare the two sensitivity reports with [unfiltered.json](unfiltered.json) and [filtered.json](filtered.json). Check the selected participants and measurements against [balanced.json](balanced.json).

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

For the broader screen, keep the same three model aliases active. The four formats use greedy generation, seed 1042, up to 256 tokens, no forced choices and no feedback. The follow-up repeats only the arithmetic and instruction tasks. The arithmetic analysis uses only the final line and preserves the whole-response diagnostic.

```bash
python -m projects.eeg.transfer_study.general "$MMLU_FREEZE/mmlu.jsonl" http://127.0.0.1:8000/v1 unforced.json
python -m projects.eeg.transfer_study.general "$MMLU_FREEZE/mmlu.jsonl" http://127.0.0.1:8000/v1 repeat.json --repeat replies.jsonl
python -m projects.eeg.transfer_study.arithmetic repeat.json replies.jsonl > arithmetic.json
```

### Additional client checks

After the initial filtered result we also scored the original context and fallback policies on all panels. Context supplies missing task and plan identifiers and fills schema defaults. Explicit model values take precedence. Fallback retains the observed native result when a text submission cannot be recorded. A recorded wrong submission ends the episode. These exploratory policies were present in the original text recovery code. The prespecified practical comparator remains first-response verbatim JSON.

To rebuild the interactive view, run `python -m projects.eeg.transfer_study.explorer` from the checkout. It reads the four verified reports in this directory's results folder and the coverage survey. It requires no model calls.

### Execution details

The H200 training job used 102.3 seconds of trainer time. No timing claim covers provisioning, model downloads or validation of these artifacts. The initial transfer study consumed approximately $5.34 of Hugging Face prepaid credits including failed starts, diagnostics and serving. The hosted server ran the pinned vLLM image with adapter loading disabled at runtime. The evaluation containers ran locally with the pinned Halo image. The server received dialogue and tool outputs. EEG arrays and grading records stayed local. The candidate training inputs and adapter are in the private training bucket.

One initial training launch and a serving launch failed before completing startup. An initial local evaluation omitted the checkout's Halo parser, so the evaluator could not parse its arguments. A subsequent H200 queue delay exhausted a startup timeout. We corrected the mount, separated queue time from startup and kept the frozen workloads. Local memory pressure then killed individual evaluator processes. We preserved completed runs and repeated interrupted model, prompt and seed combinations in full. The balanced panel also needed the pre-generation wording correction documented in [its design](BALANCED.md). The second scoring job ran that panel and the four outstanding synthetic arms at seed 1043. All completed runs contribute, including tool errors. There was no model-driven retry or replacement of failed answers.

The analysis command checks all panels by default. To run just the balanced challenge, append `--panel balanced` to the check, audit or run command. The reported study identifies one particular pair of adapter receipts. It does not silently accept new weights.

## Interactive article

The [article source](space/index.html) is a static Space. It replays the logged choices, including incorrect and missing submissions. Its waveforms come exclusively from synthetic examples. To regenerate cases.js from the unpacked kit and the checked-in report, run the following with NumPy installed. KIT must be an absolute path and must contain the archived trajectories.

```bash
ROOT="$PWD"
cd agent-docs/eeg/transfer-study/space
python "$ROOT/projects/eeg/transfer_study/space_data.py" "$KIT" "$ROOT/agent-docs/eeg/transfer-study"
```

For the release, use the [one-command evaluation and training instructions](JUDGE.md). The study packet on the Hub contains the complete model rollouts, pairing metadata, preprocessed splits and original comparator. The submitted weights are in the model repository. The original private source bundle and local review notes are excluded.
