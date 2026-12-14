# Reproduce the direct study

## Check the released answers offline

From the checkout root inside the Halo evaluator image, set `KIT` to the extracted direct study directory. The [pinned protocol](../release/evidence/replay-protocol.json) gives the image under `evaluator_image`. The [runner](../../../projects/eeg/lab/reproduce.py) needs Python 3.11 or later, NumPy and Requests. Use a new output filename.

```bash
python -m projects.eeg.lab.reproduce "$KIT" /tmp/direct-report.json
```

This CPU check uses no network. It verifies the published SHA-256 digests, including the saved responses and two checkpoint receipts. Each receipt binds its adapter files. The [scorer](DIRECT_SCORE.md) verifies the eight [fixed panels](direct-panels.json), requests and coverage, then recalculates counts and paired intervals. The primary result is `panels.unseen.table.comparisons.direct_minus_base.complete`. A successful regrade establishes what the saved answers score. It cannot establish which weights produced them.

The kit must contain `fixed/panels.json`, one JSONL per panel under `fixed/`, and `answers/{qwen,large,ablation}.jsonl`. Both `candidate/serving/` and `control/candidate/serving/` must contain `checkpoint.json`, `adapter/adapter_config.json` and `adapter/adapter_model.safetensors`.

## Collect fresh responses on one GPU

Use a Linux host with Docker, a supported NVIDIA GPU, the checkout and the same Python dependencies. The study used an H200. The server needs access to the pinned image and model downloads. Use the spectral adapter from the [primary judge kit](JUDGE.md). Set `PRIMARY` to the output directory of its `--check-only` command. Set `FRESH` to a new directory outside the release kit.

Run these **one at a time** from the host. Each prints the Docker command for that group. Execute the printed command in another terminal, wait until the server is ready, collect that group, then stop that server before moving to the next group.

```bash
python -m projects.eeg.lab.reproduce "$KIT" --server qwen --spectral "$PRIMARY/inputs/candidate/serving"
python -m projects.eeg.lab.reproduce "$KIT" "$FRESH" --collect qwen

python -m projects.eeg.lab.reproduce "$KIT" --server large
python -m projects.eeg.lab.reproduce "$KIT" "$FRESH" --collect large

python -m projects.eeg.lab.reproduce "$KIT" --server ablation
python -m projects.eeg.lab.reproduce "$KIT" "$FRESH" --collect ablation

python -m projects.eeg.lab.reproduce "$KIT" /tmp/direct-fresh.json --fresh "$FRESH"
```

The client uses loopback port 8000 and 36 workers. The first server handles the 4B base, spectral adapter and direct adapter. The second serves untuned Qwen3-30B-A3B-Instruct-2507. The last serves the [training control](ABLATION.md) alone. Each model answers 2,304 requests under the [locked settings](DIRECT.md). A server elsewhere can use the same arguments with a local port forward. Preserve incomplete archives if infrastructure fails and start the affected group in a new directory. Fresh text may differ with scheduling or hardware. The last command grades the supplied files separately and records their hashes.

## Repeat training

Use the pinned Halo evaluator image with one GPU and the checkout mounted at `/work`. Mount the Qwen3-4B-Instruct-2507 tokenizer and model configuration snapshot at revision `cdbee75f17c01a7cc42f958dc650907174af0554` at `/tokenizer`. The worker also needs the pinned base weights cached or downloadable. Start each condition with empty writable `/scratch` and `/checkpoints` mounts. Run this Bash block once with `ARM=direct` and once with `ARM=ablation`.

```bash
set -eu
cd /work
export PYTHONPATH=/work
flags=()
case "$ARM" in
  direct)
    generator=synthesis
    digest=5502b354d52ca998e58f706247cc5b785f51df4b3b8702a1bf58436e407e37ee
    ;;
  ablation)
    generator=ablation
    flags=(--control)
    digest=562d257b97d23bdf800f0e17908d463a1633ca6e5fe7624ec6edf9bc61b35f42
    ;;
  *) exit 2 ;;
esac
python -m "projects.eeg.lab.$generator" /scratch/export
python -m projects.eeg.lab.preflight /scratch/export /tokenizer /scratch/eeg-dataset "${flags[@]}"
python -m projects.eeg.halo.sft_worker --dataset /scratch/eeg-dataset \
  --preflight-sha256 "$digest" --run-dir /scratch/eeg-sft \
  --durable /checkpoints/seed-42 --seed 42 --steps 256 --save-every 256
```

The two conditions use the same [Halo recipe](../../../examples/sft/qwen3/qwen3-4b-eeg-lora.yaml). The worker checks the preflight digest and training splits, then sets the update count and accumulation in `/scratch/eeg-sft/training.yaml`. Keep the final serving bundle at `/checkpoints/seed-42/step-256/serving` with its own receipt. A new training run may yield different bytes. Keep the release digests and archived study unchanged.

### Keep the training script and library together

The H200 jobs used the public evaluator image's own `/workspace/scripts/training/sft.py` (SHA-256 `22b192b0451d3c5f1e7ab726921b18398146df791138309a5cb014b233a57ec6`) and its installed Halo package. To match this environment, stage only the project files, recipes and experiment documents into a clean `/work` folder. Keep both the checkout's `scripts` and `halo` directories off the import path inside that container.

```bash
# From the submission checkout on the host
STAGE="$(mktemp -d)"
git archive HEAD projects/eeg examples/sft agent-docs/eeg | tar -xf - -C "$STAGE"
# Mount "$STAGE" read-only at /work, set the working directory to /work and PYTHONPATH=/work.
```
