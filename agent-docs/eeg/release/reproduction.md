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
