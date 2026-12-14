# Reproduce the varied query study

Restore [the research kit](RESEARCH.md) and export its absolute path as `KIT`. Run in Bash at the checkout root with Docker. Both the [study design](VARIED.md) and the [hashes](varied-lock.json) were frozen before collecting responses. The model receives a question and optionally the available labels. Human measurements stay in the evaluator.

## Verify and score saved queries

Queries are untrusted text. Keep this operation offline in the resource-limited container. Do not mount a Docker socket, home directory, credentials or live database.

```bash
set -eu
DOC="$PWD/agent-docs/eeg/transfer-study"
IMG=public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
A="eeg-sft-$(sha256sum "$KIT/program/candidate/serving/checkpoint.json" | cut -c1-64)"
B="eeg-sft-$(sha256sum "$KIT/varied/candidate/serving/checkpoint.json" | cut -c1-64)"
OUT="$(mktemp -d)"
docker pull "$IMG"
for mode in plain dictionary
do
  args=()
  if [ "$mode" = plain ]; then args=(--hosted /kit/varied/hosted.jsonl); fi
  docker run --rm --network none --platform linux/amd64 --memory 1900m \
    --pids-limit 80 --cpus 2 --read-only --cap-drop ALL --security-opt no-new-privileges \
    --tmpfs /tmp:rw,nosuid,nodev,noexec,size=64m -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTHONPATH=/work -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -w /work -v "$PWD:/work:ro" -v "$KIT:/kit:ro" -v "$OUT:/out" --entrypoint python "$IMG" \
    -m projects.eeg.lab.program_transfer score "$mode" /kit/fixed "$A" "$B" \
    "/kit/varied/responses/$mode.jsonl" "${args[@]}" --output "/out/$mode.json"
  cmp "$OUT/$mode.json" "$DOC/results/varied-$mode.json"
done
```

## Generate new responses

Use the same aliases as above and an H200 with the [pinned vLLM settings](../release/evidence/replay-protocol.json). The server reads only model weights and the chat messages. Run the collector on the host when the server is ready.

```bash
python - "$KIT" "$A" "$B" <<'PY'
import json, subprocess, sys
from pathlib import Path
kit, first, second = sys.argv[1:]
protocol = json.loads(Path("agent-docs/eeg/release/evidence/replay-protocol.json").read_bytes())
image, _, executable, *args = protocol["server_argv"]
args = args[:args.index("--lora-modules") + 1]
mounts = []
for folder, alias in [("program", first), ("varied", second)]:
    mounts.extend(["-v", f"{kit}/{folder}/candidate/serving:/locked/{folder}/serving:ro"])
    args.append(f"{alias}=/locked/{folder}/serving/adapter")
subprocess.run([
    "docker", "run", "--rm", "--detach", "--name", "eeg-transfer",
    "--gpus", "1", "--ipc", "host", "-p", "127.0.0.1:8000:8000",
    "-e", "HF_HUB_DISABLE_IMPLICIT_TOKEN=1", "-e", "VLLM_ALLOW_RUNTIME_LORA_UPDATING=0",
    *mounts, "--entrypoint", executable, image, *args
], check=True)
PY
# Wait for /v1/models on 127.0.0.1:8000 to list both adapters.
for mode in plain dictionary
do
  python -m projects.eeg.lab.program_transfer collect "$mode" "$KIT/fixed" "$A" "$B" "$OUT/new-$mode.jsonl"
done
docker stop eeg-transfer
```

To score these answers, mount their containing directory read-only at `/new` in the offline command, replace the answers argument with `/new/new-$mode.jsonl`, choose a new output directory and omit the archive comparison. Use `--seed` with the same fresh integer in both commands for new synthetic items. Omit hosted responses in that case. The original external panels do not change.

## Repeat the fit

Use the tokenizer, writable scratch mounts and single-GPU Halo environment in [the first training instructions](PROGRAM_REPRODUCE.md#repeat-the-halo-training). Start with clean directories. The 152,953 assistant labels in training and 9,585 in validation were checked against Halo's actual collator. The training seed was 42. The [generator](../../../projects/eeg/lab/program_varied.py) has its own train and validation seeds.

```bash
cd /work
export PYTHONPATH=/work
python -m projects.eeg.lab.program_varied /scratch/export
python -m projects.eeg.lab.preflight /scratch/export /tokenizer /scratch/eeg-dataset --varied
python -m projects.eeg.halo.sft_worker --dataset /scratch/eeg-dataset \
  --preflight-sha256 527dfcf78f29fa1ffcb6ab3fe9b3a4b08da999ef9e73668cf52c5993901f7d9f \
  --run-dir /scratch/eeg-sft --durable /checkpoints/seed-42 \
  --seed 42 --steps 256 --save-every 256
```

### Keep the training script and library together

The H200 jobs used the public evaluator image's own `/workspace/scripts/training/sft.py` (SHA-256 `22b192b0451d3c5f1e7ab726921b18398146df791138309a5cb014b233a57ec6`) and its installed Halo package. To match this environment, stage only the project files, recipes and experiment documents into a clean `/work` folder. Keep both the checkout's `scripts` and `halo` directories off the import path inside that container.

```bash
# From the submission checkout on the host
STAGE="$(mktemp -d)"
git archive HEAD projects/eeg examples/sft agent-docs/eeg | tar -xf - -C "$STAGE"
# Mount "$STAGE" read-only at /work, set the working directory to /work and PYTHONPATH=/work.
```
