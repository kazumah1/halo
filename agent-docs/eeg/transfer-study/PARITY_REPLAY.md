# Replay the Qwen composition experiment

This CPU audit regrades the archived responses for the [parity experiment](PARITY.md). It does not run inference. Use the pinned Linux image below. Exact replay compares numerical tool outputs to the archived prefixes, and native macOS libraries can yield different values.

## Regrade all 18 runs

Start at the checkout root with [parity-data.tar.gz](https://huggingface.co/datasets/kazumah/halo-eeg-alpha/resolve/main/parity-data.tar.gz) and [parity-model.tar](https://huggingface.co/kazumah/halo-eeg-alpha/resolve/main/parity-model.tar) in the directory named by `PACKETS`. Use trusted copies of both archives. Cache the image first if necessary. The following commands run offline.

```bash
set -eu
DOC="$PWD/agent-docs/eeg/transfer-study"
(cd "$PACKETS" && sha256sum -c "$DOC/parity.sha256")
KIT=$(mktemp -d)
tar -xf "$PACKETS/parity-model.tar" -C "$KIT"
tar -xzf "$PACKETS/parity-data.tar.gz" -C "$KIT"
IMAGE=public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
EVEN=ac1d6dbf26b2cea175d424fa246badf6120ec41fed9ffaf0c3be63f81791121c
ODD=5579b33d6a8d106840a8ca92d89ec0553ba2fa77f6a1d667d144e43d593d44aa

docker run -i --rm --pull never --network none --platform linux/amd64 \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e USER=halo -e HF_HOME=/tmp/hf \
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor -e PYTHONPATH=/work -e PYTHONDONTWRITEBYTECODE=1 \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HF_HUB_OFFLINE=1 \
  -v "$PWD:/work:ro" -v "$KIT:/out:ro" -w /out \
  --entrypoint bash "$IMAGE" -se -- "$EVEN" "$ODD" <<'SH'
sha256sum --quiet -c model.sha256 dataset.sha256
cmp qpanel/composition.json /work/agent-docs/eeg/transfer-study/composition-lock.json
python -m projects.eeg.halo.freeze --source qpanel/data --output qpanel/frozen --verify --contract-version v4
python -m projects.eeg.halo.sft_checkpoint verify --bundle parity/0/candidate/serving --receipt-sha256 "$1"
python -m projects.eeg.halo.sft_checkpoint verify --bundle parity/1/candidate/serving --receipt-sha256 "$2"
python -m projects.eeg.transfer_study.parity export /tmp/rebuilt --validation-lineages 8
for fold in 0 1; do
  diff -r /tmp/rebuilt/$fold/export parity/$fold/export
  cmp /tmp/rebuilt/$fold/coverage.json parity/$fold/coverage.json
done
python -m projects.eeg.transfer_study.composition_score qpanel qeval/composition "$1" "$2" > /tmp/result.json
cmp composition-summary.json /tmp/result.json
python -m projects.eeg.transfer_study.composition_score --plain qpanel qplain/composition-plain "$1" "$2" > /tmp/plain.json
cmp composition-plain.json /tmp/plain.json
cat /tmp/result.json /tmp/plain.json
SH
```

The checksum lists cover the extracted files. Independent checks bind the two adapter receipts and the [pre-inference panel lock](composition-lock.json). A successful final comparison means the recovered analysis matches the archived summary byte for byte.

## Read the results

For each task and sampling seed, `held` uses the adapter trained on the opposite fold and `familiar` uses the matching fold. The same base-model answer serves both comparisons. Read `episodes` for the three totals out of 96 each, `by_seed` for matched counts and `by_model` for each fit's two 48-request subsets and 48 paired trials. Both directions must pass on the same recording and seed for a pair to pass. `contrasts` reports held minus comparator as a fraction. The 10,000 bootstrap draws resample 16 recordings, keeping all six requests per recording together. `verbatim_direct` accepts a valid first standalone JSON submission or a direct native success before a reminder.

## Rebuild or rerun

Each `parity/0` (even) or `parity/1` (odd) directory includes 72 demonstrations in `export`, the 64 training and eight validation rows in `dataset`, and the step-64 adapter and trainer metadata in `candidate`. To retrain, follow [the training commands](REPRODUCE.md#repeat-training) separately for each fold with its own export, eight validation lineages and the SHA-256 of that fold's `dataset/eeg-preflight.json`. Resume-only optimizer state is excluded. A new training run needs its own checkpoint receipt.

For fresh inference, serve the two adapters as `eeg-sft-$EVEN` and `eeg-sft-$ODD` alongside `eeg-base` using the [pinned server settings](../release/evidence/replay-protocol.json). Inside the Halo evaluator, mount `qpanel/pilot` at `/pilot`, `qpanel/frozen/freeze.json` at `/freeze.json`, and each fold's `candidate/serving` at `/locked/original/serving` (even) or `/locked/candidate/serving` (odd). With the same receipt variables, loopback access to the server and an empty writable `/results`, run from the checkout root.

```bash
python -m projects.eeg.transfer_study.measure --panel composition --original "$EVEN" --candidate "$ODD" \
  --url http://127.0.0.1:8000/v1 --output /results
```

Pass the new results directory in place of `qeval/composition` when scoring. Fresh sampled responses can differ from the archived responses.

Repeat the measurement with `--panel composition-plain` in a separate empty output directory to reproduce the later no-checklist diagnostic. Use `--plain` and that directory in place of `qplain/composition-plain` when scoring.
