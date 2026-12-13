#!/bin/sh
# Run in the Halo training image with the training snapshot's dataset/ at /scratch/eeg-dataset.
set -eu
umask 077
case "${1:-}" in
    '') mode=train ;;
    --check-only) mode=check ;;
    *) echo "Usage: sh projects/eeg/halo/retrain.sh [--check-only]" >&2; exit 2 ;;
esac
[ "$#" -le 1 ] || exit 2
[ "$mode" = check ] || mkdir /checkpoints/halo-eeg
for seed in 42 43 44; do
    run=/scratch/eeg-sft
    if [ "$seed" != 42 ]; then run="$run-$seed"; fi
    set -- --dataset /scratch/eeg-dataset --seed "$seed" --steps 24 --save-every 4 --run-dir "$run" \
        --preflight-sha256 628a5ba2ad251a417118636dc0272c487cf308d60ddab88a6483242802fa7aa2
    if [ "$mode" = check ]; then
        python -m projects.eeg.halo.sft_pilot "$@"
        for file in inputs.json training.yaml; do
            cmp "$run/$file" "/model/seed-$seed/state/$file"
        done
        echo "Seed $seed matches the recorded training inputs and configuration."
    else
        python -m projects.eeg.halo.sft_worker "$@" --durable "/checkpoints/halo-eeg/seed-$seed"
    fi
done
