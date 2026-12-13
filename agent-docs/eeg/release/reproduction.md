# Reproduce the sealed Halo EEG comparison

The three paired repetitions used training seeds 42, 43 and 44 with
sampling seeds 1042, 1043 and 1044. The comparison used the frozen
spectral v4 interface and one H200. Checkpoint receipts, the native
rollout settings and the reported results are in the review evidence.
[Replay provenance](evidence/sealed-replay-provenance.json) · [Sealed aggregate](evidence/sealed-aggregate.json)

The evaluator runtime in Git commit
`0028d5f3e984251329fb0b8bae5ad82a0ded340a` matches the locked evaluator
under the seven paths checked by the launcher. The launcher independently
verifies that runtime identity before using it. The checkout's current
report code aggregates the native trajectories.

## Run the paired evaluation

Use a full Git clone of the release branch on an x86_64 Linux host with Docker, Python 3.12+, one H200 and the NVIDIA container runtime. The host launches the pinned Halo 1.3.0 evaluator and vLLM images. It needs access to the Docker daemon and the historical evaluator commit. A checkout without Git history or a container without Docker cannot run this launcher.

Set `MODEL_REV` and `EVAL_REV` to the corresponding Hugging Face `owner/repo@40-character-commit` identifiers. The model snapshot contains `seed-{42,43,44}/serving/` and each seed's `state/inputs.json` and `state/training.yaml`. The evaluation snapshot contains `cohort/public/`, `cohort/trusted/` and the [isolation receipt](evidence/isolation.json) at its root. The two public revisions and live timing are pending.

```bash
python3 -m projects.eeg.halo.release_eval --model "$MODEL_REV" --evaluation "$EVAL_REV" --scratch "$SCRATCH"
```

Choose a new scratch path outside the checkout. The launcher downloads only the required paths anonymously. It verifies each adapter and the frozen cohort before starting inference. It prints per-seed and pooled successes with and without recovery and writes `comparison.json` alongside `replay/report.json`. For a staged copy, replace the two revision arguments with `--inputs "$LOCK_DIRECTORY" --cohort "$FROZEN_COHORT"`. Add `--check-only` to stop before inference. The staged check passed on a clean clone. It validates inputs only.

The protocol deliberately binds three different adapters to three sampling seeds. This command reproduces that paired design. It does not estimate one fixed adapter across three sampling seeds.

## Run inside the Halo image

The evaluator needs neither a Docker socket nor Git history. Use a disposable Halo container on the same Linux GPU host as the server. Mount an empty private scratch directory at the same absolute path on both sides (`-v "$SCRATCH:$SCRATCH"`) and use `--network host` for the evaluator to reach host loopback. Leave `/pilot` and `/adapter-{42,43,44}` free and writable in the evaluator. The checkout must match a reviewed evaluator digest.

Inside Halo, stage the inputs, verify them and print the server command.

```bash
python -m projects.eeg.halo.served_release_eval --model "$MODEL_REV" --evaluation "$EVAL_REV" \
  --scratch "$SCRATCH" --print-server-command
```

Run the printed Docker command on the host. It starts the pinned vLLM image with the locked arguments and three read-only adapters. Docker publishes port 8000 only on host loopback. Wait for `curl -fsS http://127.0.0.1:8000/health` to succeed. Then score both arms for all three seed pairs inside Halo using the same scratch directory.

```bash
python -m projects.eeg.halo.served_release_eval --model "$MODEL_REV" --evaluation "$EVAL_REV" \
  --scratch "$SCRATCH" --server-url http://127.0.0.1:8000/v1
```

The evaluator verifies the real cohort directory before using a temporary `/pilot` link. It verifies one adapter at a time under the exact path advertised by vLLM, using a temporary copy or an existing read-only mount. It removes its temporary paths on exit. Keep scratch private because it contains trajectories as well as `report.json` and `summary.json`. Stop the server on the host with `docker stop eeg-vllm` when done.

For input validation alone use `--check-only` in place of `--server-url`. This passed with locally staged files for all three seeds. Anonymous downloads and live scoring through this launcher remain unverified.

## Original low-level launcher

On an x86_64 Linux machine with an NVIDIA GPU, Docker and Python 3.12 or
newer, stage the frozen cohort directory and its separately trusted freeze.
Copy the replay protocol into the directory with the isolation receipt
and the three checkpoint bundles. Stage each bundle's `inputs.json` and
`training.yaml` at the relative paths specified by the protocol. Use a new
scratch directory outside the source checkout and input directory.
[Replay protocol](evidence/replay-protocol.json)

This copy retains the frozen inputs and exact vLLM arguments. It omits the
provider-specific scheduling preamble. Its SHA-256 is
`f4a96fac21b0a2cebb72dce3be2ad0a67dc238fe97111cb5a7a3563873a5e8ac`.
New reports record this digest, and the archived result retains the original
preregistration digest. The replay protocol records that original digest
under `source_protocol_sha256`.

```bash
python3 projects/eeg/halo/replay_sealed_on_node.py \
  --cohort "$FROZEN_COHORT" --freeze "$FREEZE" --protocol "$PROTOCOL" \
  --protocol-sha256 f4a96fac21b0a2cebb72dce3be2ad0a67dc238fe97111cb5a7a3563873a5e8ac \
  --scratch "$SCRATCH" \
  --evaluator-projection 0028d5f3e984251329fb0b8bae5ad82a0ded340a
```

Add `--check-only` for the offline identity and compatibility checks.
The live command starts the pinned public vLLM container with the base
and three read-only LoRA adapters. The pinned Halo evaluator runs both
arms for each seed and writes the six native archives and `report.json`
to scratch. A successful run also records the elapsed wall time, available
GPU and driver details, image references, and protocol and report digests
in `replay-execution.json`. The official command, timing and public artifact
destinations await the clean GPU replay and release decision.

Verify the completed replay against the archived aggregate.

```bash
python3 -m projects.eeg.halo.verify_sealed_replay \
  --original agent-docs/eeg/release/evidence/sealed-aggregate.json \
  --protocol "$PROTOCOL" --scratch "$SCRATCH"
```

The verification first checks the cohort, isolation, seed and checkpoint
identities and verifies the execution receipt. It then reports
`exact_metrics` if the pooled and per-seed metrics match. The protocol
digest changes to the release digest and the native archive digests can
vary. If any metric differs under the locked inputs, the verification
reports `replication_with_differences` and lists the differences by
arm and seed where applicable.

## Check the recorded Modal replication

This command checks the archived result of the separate H200 sidecar replay.
It verifies the matched cohort and checkpoint receipts and reports each
aggregate difference. It runs on CPU from a clean checkout without model
weights or sealed inputs.

```bash
python3 -m projects.eeg.halo.verify_sealed_replay \
  --original agent-docs/eeg/release/evidence/sealed-aggregate.json \
  --protocol agent-docs/eeg/release/evidence/replay-protocol.json \
  --scratch agent-docs/eeg/release/evidence/modal-replay
```

The recorded comparison is `replication_with_differences`. The sidecar
execution and its timing are separate from the live one-node Docker run.

## Retrain the three adapters

Use the pinned Halo training image with one visible H200. Mount the training snapshot's `dataset/` directory read-only at `/scratch/eeg-dataset` and a fresh writable volume at `/checkpoints`. Start at the repository root. The [training script](../../../projects/eeg/halo/retrain.sh) calls the same stock Halo worker with each seed, 24 steps and checkpoints every four steps. It preserves the original paths because those appear in the configuration hashes.

```sh
sh projects/eeg/halo/retrain.sh
```

For an offline CPU check, also mount the model snapshot at `/model` and run the command below in a separate fresh container. This reopens the 35 training and five validation examples, verifies their fingerprints, regenerates all three pairs of `inputs.json` and `training.yaml` and compares each file byte for byte with the snapshot. All six comparisons passed in the pinned image. This check does not train the model.

```sh
sh projects/eeg/halo/retrain.sh --check-only
```

Each new adapter is under `/checkpoints/halo-eeg/seed-<seed>/step-24/serving`. Keep new receipts outside the locked replay. To test a retrained model on fresh items, use the new serving directories as the three read-only mounts and replace the receipt hashes in the corresponding vLLM aliases and fresh scoring commands with the SHA-256 of each new `checkpoint.json`. The original sealed replay accepts only its original weights.

## Generate fresh requests

Start a fresh Halo container with host networking and the server's adapter paths mounted read-only. Include `-v "$SCRATCH/inputs/seed-42/serving:/adapter-42:ro"` and equivalent mounts for 43 and 44. Keep the new cohort separate from sealed inputs. Use a standalone Git checkout in the matching Halo image. Run both blocks in the same shell so the temporary directory remains available. Change the master seed for new signal draws. This exercises data generation and verification. Random task IDs mean repeated builds need saved assignments for identical IDs.

```bash
set -eu
out=$(mktemp -d)
python - "$out/config.json" 20261213 <<'PYTHON'
import json, pathlib, sys
cfg = json.loads(pathlib.Path("projects/eeg/data/configs/spectral_dev_v1.json").read_text())
cfg["master_seed"] = int(sys.argv[2])
pathlib.Path(sys.argv[1]).write_text(json.dumps(cfg))
PYTHON
python -m projects.eeg.data.collection --config "$out/config.json" --output "$out/source" --include-blind --n-lineages 40
python -m projects.eeg.halo.freeze --source "$out/source" --output "$out/frozen" --split blind_test --minimum-cases 1 --contract-version v4
python -m projects.eeg.halo.freeze --source "$out/source" --output "$out/frozen" --split blind_test --contract-version v4 --verify
```

In a clean clone this example produced five held-out requests from four lineages. The fresh bundle passed preflight for all three adapters without inference. It creates a fresh split for separate evaluation. The sealed replay rejects substituted items by design.

To score base and adapter on the fresh split, build the evaluator bundle at `/pilot` and score each paired seed against the vLLM server from the previous section. Repeat with `seed-43`/`1043` and `seed-44`/`1044`, reading each receipt digest from the [replay protocol](evidence/replay-protocol.json).

```bash
python -m projects.eeg.halo.bundle build --source "$out/source" --frozen "$out/frozen" --output /pilot --split blind_test
RECEIPT_42=$(python -c 'import json
plan = json.load(open("agent-docs/eeg/release/evidence/replay-protocol.json"))
print(next(r["receipt_sha256"] for r in plan["repetitions"] if r["training_seed"] == 42))')
mkdir "$out/seed-42"
python -m projects.eeg.halo.node_score --cohort /pilot --expected-freeze "$out/frozen/freeze.json" \
  --bundle /adapter-42 --receipt-sha256 "$RECEIPT_42" --fresh-cohort \
  score --base-url http://127.0.0.1:8000/v1 --arm pair --sampling-seed 1042 --output-dir "$out/seed-42"
```

The bundle carries the same frozen sampling settings and grader as the sealed cohort. `--fresh-cohort` refuses the sealed cohort and any sealed input.

## Check sensitivity to wording

Run this after a completed replay, with `EXPORT` pointing to the training snapshot's `export/` directory. This reports only aggregate counts for the new run. The archived [sensitivity results](evidence/wording-overlap.json) use the original six trajectory files.

```bash
python3 -m projects.eeg.evaluation.wording_overlap --export "$EXPORT" \
  --dataset "$SCRATCH/inputs/cohort/trusted/blind_test.jsonl" \
  --archives "$SCRATCH/replay" --report "$SCRATCH/replay/report.json"
```

## Verify release files offline

Use the three staged roots before upload. Compare the [model card](model-card-draft.md), [training card](dataset-card-draft.md) and [evaluation card](evaluation-card-draft.md) to the actual files. The inventory checks all 26 model and training payload files, the cohort freeze, the isolation receipt and the three checkpoint receipts. Check the returned card warnings separately.

```bash
python -m projects.eeg.halo.release_inventory --model "$MODEL_DIR" --training "$TRAIN_DIR" --evaluation "$EVAL_DIR"
```

## Supplemental checks

The [full holdout client replay](evidence/holdout-clients.json) used the original 72-recording bundle, pair manifest and nine archived trajectory files under `rep-{42,43,44}/`. Those private inputs are required for the command below. It checks their hashes and the original native grades before applying the same client policies used in the reproducible 24-recording study.

```bash
python -m projects.eeg.halo.holdout_clients --cohort /pilot --pairs /pairs.json --archives /runs
```

- [Regenerate and score the 24 fixed-adapter pairs](fixed-adapter.md). The same recipe rebuilds the dataset from the public deterministic key.
- To repeat the JSON client analysis on archived original results, run `python -m projects.eeg.evaluation.text_recovery --cohort "$FROZEN_COHORT" --archives "$ARCHIVES" --report agent-docs/eeg/release/evidence/sealed-aggregate.json`. This retrospective check requires the exact original native archives. The published aggregate alone cannot regenerate those transcripts.
- For the one-letter general check, obtain the four test parquet files from [the pinned MMLU revision](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe). Preserve each subject directory under `MMLU_ROOT`. Use conceptual_physics, formal_logic, high_school_macroeconomics and high_school_world_history. The original freeze command verifies all four hashes. With the same vLLM server and adapter aliases available on loopback, run the two commands below. The second command uses the frozen questions and choices only as input. It scores all 400 one-token completions against the labels locally.

```bash
python -m projects.eeg.halo.general_regression freeze --source "$MMLU_ROOT" --output "$MMLU_FREEZE"
python -m projects.eeg.halo.forced_choice --dataset "$MMLU_FREEZE/mmlu.jsonl" --base-url http://127.0.0.1:8000/v1 --output "$CHOICE_REPORT"
```
