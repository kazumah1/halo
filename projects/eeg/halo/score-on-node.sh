#!/usr/bin/env bash
# Score one model arm or a matched pair on one local NVIDIA GPU.
set -euo pipefail

if [[ $# != 7 && $# != 11 ]]; then
  printf 'Usage: bash %s COHORT EXPECTED_FREEZE ADAPTER_BUNDLE RECEIPT_SHA256 base|trained|pair SAMPLING_SEED SCRATCH [PROTOCOL PROTOCOL_SHA256 ISOLATION_RECEIPT TRAINING_INPUTS]\n' "$0" >&2
  exit 2
fi
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cohort=$(cd -- "$1" && pwd -P)
freeze=$(cd -- "$(dirname "$2")" && printf '%s/%s\n' "$(pwd -P)" "$(basename "$2")")
bundle=$(cd -- "$3" && pwd -P)
receipt=$4
arm=$5
seed=$6
mkdir -p -- "$7"
scratch=$(cd -- "$7" && pwd -P)
case "$scratch/" in
  "$repo/"*) printf 'SCRATCH must be outside the checkout.\n' >&2; exit 2 ;;
esac
if [[ ! -f "$freeze" || ! "$receipt" =~ ^[a-f0-9]{64}$ || ! "$seed" =~ ^[0-9]{1,18}$ ]]; then
  printf 'Supply the expected freeze, its adapter receipt SHA-256 and a nonnegative integer sampling seed.\n' >&2
  exit 2
fi
case "$arm" in
  base|trained|pair) ;;
  *) printf 'Select base, trained or pair.\n' >&2; exit 2 ;;
esac

evaluator_image=public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
server_image=public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db
archive="$scratch/$arm-$seed"
mkdir -- "$archive"
mkdir -p -- "$scratch/public-hf-cache"
run_tree=$(mktemp -d "$scratch/halo-eeg-node.XXXXXX")
network=${run_tree##*/}
server="$network-server"
evaluator="$network-evaluator"
cleanup() {
  docker rm -f "$evaluator" >/dev/null 2>&1 || true
  if docker inspect "$server" >/dev/null 2>&1; then
    docker stop --time 10 "$server" >/dev/null 2>&1 || true
    docker logs "$server" > "$archive/server.log" 2>&1 || true
  fi
  docker rm -f "$server" >/dev/null 2>&1 || true
  docker network rm "$network" >/dev/null 2>&1 || true
  rm -rf -- "$run_tree"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

revision=$(git -C "$repo" rev-parse HEAD)
printf '%s\n' "$revision" > "$archive/evaluator-commit.txt"
printf 'evaluator %s\nserver %s\n' "$evaluator_image" "$server_image" > "$archive/images.txt"
git -C "$repo" archive "$revision" | tar -x -C "$run_tree"
eval_mounts=(
  -v "$run_tree:/workspace:ro" -w /workspace -e PYTHONPATH=/workspace
  -v "$cohort:/pilot:ro" -v "$bundle:/adapter-bundle:ro" -v "$freeze:/expected-freeze.json:ro"
)
input_args=(--cohort /pilot --expected-freeze /expected-freeze.json --bundle /adapter-bundle
            --receipt-sha256 "$receipt" --evaluator-commit "$revision")
if [[ $# == 11 ]]; then
  resolve_file() {
    if [[ ! -f "$1" ]]; then
      printf 'Missing sealed scoring file: %s\n' "$1" >&2
      return 2
    fi
    (cd -- "$(dirname "$1")" && printf '%s/%s\n' "$(pwd -P)" "$(basename "$1")")
  }
  protocol=$(resolve_file "$8")
  protocol_digest=$9
  isolation=$(resolve_file "${10}")
  training_inputs=$(resolve_file "${11}")
  eval_mounts+=(
    -v "$protocol:/sealed-protocol.json:ro" -v "$isolation:/sealed-isolation.json:ro"
    -v "$training_inputs:/training-inputs.json:ro"
  )
  input_args+=(--protocol /sealed-protocol.json --protocol-sha256 "$protocol_digest"
               --isolation-receipt /sealed-isolation.json --training-inputs /training-inputs.json)
fi
model_spec=$(docker run --rm --network none --entrypoint python "${eval_mounts[@]}" "$evaluator_image" \
  -m projects.eeg.halo.node_score "${input_args[@]}" preflight --sampling-seed "$seed")
read -r base_model base_revision <<< "$model_spec"
printf '%s\n' "$model_spec" > "$archive/verified-base.txt"

docker network create "$network" >/dev/null
docker run --detach --name "$server" --network "$network" --gpus 1 --ipc host \
  -e HF_HOME=/hf-cache -e HF_HUB_DISABLE_IMPLICIT_TOKEN=1 -e VLLM_ALLOW_RUNTIME_LORA_UPDATING=0 \
  -v "$scratch/public-hf-cache:/hf-cache" -v "$bundle:/adapter-bundle:ro" "$server_image" \
  "$base_model" --revision "$base_revision" --served-model-name eeg-base \
  --host 0.0.0.0 --port 8000 --dtype bfloat16 --max-model-len 16384 \
  --weight-transfer-config '{"backend":"nccl"}' --moe-backend triton --return-tokens-as-token-ids \
  --logprobs-mode processed_logprobs --enable-auto-tool-choice --tool-call-parser hermes \
  --enable-lora --max-lora-rank 64 --lora-modules "eeg-sft-$receipt=/adapter-bundle/adapter" >/dev/null
docker inspect --format '{{json .Config.Cmd}}' "$server" > "$archive/server-command.json"

ready=
for ((attempt = 0; attempt < 150; attempt++)); do
  if [[ "$(docker inspect --format '{{.State.Running}}' "$server")" != true ]]; then
    printf 'vLLM stopped during startup. See %s/server.log.\n' "$archive" >&2
    exit 1
  fi
  if docker exec "$server" python3 -c \
    'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2).close()' \
    >/dev/null 2>&1; then
    ready=yes
    break
  fi
  sleep 4
done
if [[ -z "$ready" ]]; then
  printf 'vLLM did not become ready. See %s/server.log.\n' "$archive" >&2
  exit 1
fi

docker run --rm --name "$evaluator" --network "$network" --entrypoint python \
  "${eval_mounts[@]}" -v "$archive:/archive" "$evaluator_image" \
  -m projects.eeg.halo.node_score "${input_args[@]}" score --base-url "http://$server:8000/v1" \
  --arm "$arm" --sampling-seed "$seed" --output-dir /archive
cat "$archive/score.json"
