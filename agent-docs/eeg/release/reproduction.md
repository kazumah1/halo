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

On an x86_64 Linux machine with an NVIDIA GPU, Docker and Python 3.12 or
newer, stage the frozen cohort directory, its separately trusted freeze,
and the locked protocol and isolation receipt. Stage the three checkpoint
bundles and their `inputs.json` and `training.yaml` at the relative paths
specified by the protocol. Use a new scratch directory outside the source
checkout and input directory.

```bash
python3 projects/eeg/halo/replay_sealed_on_node.py \
  --cohort "$FROZEN_COHORT" --freeze "$FREEZE" --protocol "$PROTOCOL" \
  --protocol-sha256 "$PROTOCOL_SHA256" --scratch "$SCRATCH" \
  --evaluator-projection 0028d5f3e984251329fb0b8bae5ad82a0ded340a
```

Add `--check-only` for the offline identity and compatibility checks.
The live command starts the pinned public vLLM container with the base
and three read-only LoRA adapters. The pinned Halo evaluator runs both
arms for each seed and writes the six native archives and the summary to
scratch. The official command, timing and public artifact destinations
await the clean GPU replay and release decision.
