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

This path needs no Docker socket and no Git history. The checkout's evaluator sources must match, by content, the locked evaluator or a later version whose changes leave its scoring path untouched. First stage the inputs and print the vLLM launch on a host with Docker and one GPU:

```bash
python -m projects.eeg.halo.served_release_eval --model "$MODEL_REV" --evaluation "$EVAL_REV" \
  --scratch "$SCRATCH" --print-server-command
```

Run the printed command, which starts the pinned vLLM image with the locked arguments and the three adapters, on the host network. Then score both arms for the three paired seeds from inside the Halo image with the same scratch:

```bash
python -m projects.eeg.halo.served_release_eval --model "$MODEL_REV" --evaluation "$EVAL_REV" \
  --scratch "$SCRATCH" --server-url http://127.0.0.1:8000/v1
```

It links the cohort at `/pilot`, the path in its frozen evaluation config, so `/pilot` must be free. Each repetition runs through `node_score` with the sealed checks and sampling seed. It writes `report.json` and `summary.json`, which hold per-seed and pooled successes with and without recovery. Use `--check-only` in place of `--server-url` to verify the inputs without inference.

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

In the matching Halo training image, point `DATASET` to the training snapshot's preprocessed `dataset/` folder and `RUNS` to an existing writable scratch directory. Use one visible H200 and fresh subdirectories.

```bash
set -eu
for seed in 42 43 44; do
  python -m projects.eeg.halo.sft_worker --dataset "$DATASET" \
    --preflight-sha256 628a5ba2ad251a417118636dc0272c487cf308d60ddab88a6483242802fa7aa2 \
    --seed "$seed" --steps 24 --run-dir "$RUNS/run-$seed" --durable "$RUNS/seed-$seed"
done
```

A new training run produces new receipts. Keep them separate from the immutable original replay protocol.

## Generate fresh requests

From a Git checkout inside the matching Halo image, run the following in a fresh shell. Change the master seed for new signal draws. This exercises data generation and verification. Random task IDs mean repeated builds need saved assignments for identical IDs.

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

The example produced five held-out requests from four lineages. It creates a fresh split for separate evaluation. The sealed replay rejects substituted items by design.

To score base and adapter on the fresh split, build the evaluator bundle at `/pilot` and score each paired seed against the vLLM server from the previous section. Repeat with `seed-43`/`1043` and `seed-44`/`1044`, reading each receipt digest from the [replay protocol](evidence/replay-protocol.json).

```bash
python -m projects.eeg.halo.bundle build --source "$out/source" --frozen "$out/frozen" --output /pilot --split blind_test
mkdir "$out/seed-42"
python -m projects.eeg.halo.node_score --cohort /pilot --expected-freeze "$out/frozen/freeze.json" \
  --bundle "$SCRATCH/inputs/seed-42/serving" --receipt-sha256 "$RECEIPT_42" --fresh-cohort \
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

Use the three staged roots before upload. The inventory checks all 26 model and training payload files, the cohort freeze, the isolation receipt and the three checkpoint receipts. Check the returned card warnings separately.

```bash
python -m projects.eeg.halo.release_inventory --model "$MODEL_DIR" --training "$TRAIN_DIR" --evaluation "$EVAL_DIR"
```

## Supplemental checks

- [Regenerate and score the 24 fixed-adapter pairs](fixed-adapter.md). The same recipe rebuilds the dataset from the public deterministic key.
- To repeat the JSON client analysis on archived original results, run `python -m projects.eeg.evaluation.text_recovery --cohort "$FROZEN_COHORT" --archives "$ARCHIVES" --report agent-docs/eeg/release/evidence/sealed-aggregate.json`. This retrospective check requires the exact original native archives. The published aggregate alone cannot regenerate those transcripts.
- For the one-letter general check, obtain the four test parquet files from [the pinned MMLU revision](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe). Preserve each subject directory under `MMLU_ROOT`. Use conceptual_physics, formal_logic, high_school_macroeconomics and high_school_world_history. The original freeze command verifies all four hashes. With the same vLLM server and adapter aliases available on loopback, run the two commands below. The second command uses the frozen questions and choices only as input. It scores all 400 one-token completions against the labels locally.

```bash
python -m projects.eeg.halo.general_regression freeze --source "$MMLU_ROOT" --output "$MMLU_FREEZE"
python -m projects.eeg.halo.forced_choice --dataset "$MMLU_FREEZE/mmlu.jsonl" --base-url http://127.0.0.1:8000/v1 --output "$CHOICE_REPORT"
```
