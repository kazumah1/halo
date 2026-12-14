# Replay the writing study and the second backbone

The following steps restore the extra responses and verify their identities without calling a model. First restore the [research kit](RESEARCH.md) in the same Bash session, including the fixed tables and both Qwen adapter receipts. Keep the working directory at the checkout root.

## Additional archives

```bash
(
  set -eu
  cd "$WORK"
  curl -fsSL "$HF/$REPO/ministral-study.tar" -o ministral-study.tar
  curl -fsSL "$HF/datasets/$REPO/independent-study.tar.gz" -o independent-study.tar.gz
  sha256sum -c "$DOC/independent.sha256"
  tar -xf ministral-study.tar -C "$KIT"
  tar -xzf independent-study.tar.gz -C "$KIT"
  cd "$KIT"
  sha256sum -c "$DOC/notes.sha256"
  sha256sum -c "$DOC/ministral.sha256"
)
```

## Regrade both archives

The responses contain untrusted SQL. Use only a disposable offline evaluator with read-only inputs. The code rebuilds every expected request, checks the stored hashes, then executes each query on hidden tables.

```bash
set -eu
IMG=public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
A="eeg-sft-$(sha256sum "$KIT/program/candidate/serving/checkpoint.json" | cut -c1-64)"
B="eeg-sft-$(sha256sum "$KIT/varied/candidate/serving/checkpoint.json" | cut -c1-64)"
OUT="$(mktemp -d)"
docker pull "$IMG"
grade_eeg_study() {
  docker run --rm --network none --platform linux/amd64 --memory 1850m \
    --pids-limit 80 --cpus 2 --read-only --cap-drop ALL --security-opt no-new-privileges \
    --tmpfs /tmp:rw,nosuid,nodev,noexec,size=64m -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTHONPATH=/work -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -w /work -v "$PWD:/work:ro" -v "$KIT:/kit:ro" -v "$OUT:/out" \
    --entrypoint python "$IMG" -m "$@"
}
grade_eeg_study projects.eeg.lab.notes_study score "$A" "$B" /kit/notes/answers.jsonl --output /out/notes.json
grade_eeg_study projects.eeg.lab.ministral_eval score /out/ministral.json --answers /kit/ministral/answers.jsonl --root /kit/fixed
cmp "$OUT/notes.json" "$DOC/results/notes.json"
cmp "$OUT/ministral.json" "$DOC/results/ministral.json"
```

## Generate fresh responses

For the [writing study](NOTES.md), keep the aliases above. Start the Qwen server as in [the varied comparison](VARIED_REPRODUCE.md#generate-new-responses). Once both adapters are listed, replace the collection loop with this command, then stop the server.

```bash
python -m projects.eeg.lab.notes_study collect "$A" "$B" "$OUT/new-notes.jsonl"
```

For the second backbone, use the step 256 adapter or [repeat training](MINISTRAL.md). First create the prompts from the local kit. Only prompts and weights go to the H200. Use the same Halo image and staging layout as in the training instructions. Mount the prompts at `/input/prompts.jsonl` and the directory `$KIT/ministral/candidate/serving/adapter` at `/adapter` read-only. Use an empty writable `/output` directory and allow access to the pinned base weights.

```bash
# Host
python -m projects.eeg.lab.ministral_eval emit "$OUT/prompts.jsonl" --root "$KIT/fixed"
sha256sum "$OUT/prompts.jsonl"
# Expected ae1de2d5250eff1a57c7e90eb25ad5368bf582899231a1321a73b479f62836d9

# Halo image, working directory /work
PYTHONPATH=/work HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python -m projects.eeg.lab.ministral_eval generate \
  /output/new-ministral.jsonl --prompts /input/prompts.jsonl --adapter /adapter
```

Copy the new answers into a fresh kit copy in place of the corresponding archived answers. Rerun only the grading commands with a new output directory and omit both `cmp` calls. Compare complete pairs to the [writing study](NOTES_RESULTS.md) and [second backbone](MINISTRAL_RESULTS.md). A new inference run can differ from archived text.
