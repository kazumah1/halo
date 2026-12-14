# Reproduce the unified experiment

Start at the root of the submitted checkout. The original upstream project predates these experiments. The same evaluator runs the unmodified base model and the tuned model on the same H200. The [study plan](UNIFIED.md) fixes seed 42 as primary and seed 73 as a separate repetition. The unified model uses the pinned Ministral base and one adapter. The four [earlier fits](PAIRED_REPLAY.md) serve only as controls.

## One node

Inside the official Linux Halo image pinned below, run the following from a clean checkout with one H200. After publication it downloads the original pinned base and [primary adapter](https://huggingface.co/kazumah/halo-eeg-unified) without credentials. During private review use `--local-adapter /path/to/adapter` with the downloaded flat repository instead.

```bash
python -m projects.eeg.lab.unified_node
```

The process generates both sets of text before grading in a separate Linux process. The worker has a clean environment, 180 CPU seconds, a 3,400 MiB address-space limit, no network or new file opens after loading inputs and a bounded in-memory SQLite database. It requires native Linux with libseccomp and permission to apply a more restrictive filter. It stops if isolation or its reference calculation fails. The command prints a new directory under /tmp containing both response files and report.json. Use `--output` with a new directory outside the source tree to keep those files elsewhere.

On a Linux Docker host with NVIDIA Container Toolkit, use the commands below. This route runs inference in the same pinned image and grades in a separate CPU container with no network. A Docker client and daemon are required only for this route. The second command retrains before generating answers.

```bash
python -m projects.eeg.lab.unified_judge
python -m projects.eeg.lab.unified_judge --retrain
```

Either evaluator accepts `--fresh-seed 20261213` for the reported label and wording stress test. Any other integer produces a different reassignment. Only the labels and assignment of existing phrase pairs change. The numerical settings, four test tables up to relabeling, and schema remain fixed.

## Reproduce the primary scores without inference

Download answers.jsonl from the [dataset](https://huggingface.co/datasets/kazumah/halo-eeg-unified) into a new directory named replay-input. For the stress test substitute remix.jsonl and supply the matching fresh seed at scoring. On a Docker host, from the checkout root, use these commands.

```bash
mkdir replay-input/saved
head -n 1728 replay-input/answers.jsonl > replay-input/saved/base.jsonl
tail -n +1729 replay-input/answers.jsonl > replay-input/saved/train42.jsonl
python -m projects.eeg.lab.unified_judge --answers replay-input/saved
```

The native image command also accepts `--answers replay-input/saved`. For a CPU input audit run `python -m projects.eeg.lab.unified_export regenerated` in the image with a new output folder. Compare the resulting training, validation, request and instruction files byte for byte with the dataset. On a Docker host `python -m projects.eeg.lab.unified_judge --check-only` verifies tokenization and training labels without fitting a model.

## Verify and rescore saved answers

Copy unified-data.tar.gz and contents.json into a clean folder named replay-input. Both files are in the dataset. Only the optional two-fit weight inventory requires unified-models.tar.gz, an internal replication archive which is separate from the distributed primary adapter. Skip the weights-only line without that archive. The verifier checks digests against this checkout and checks individual members before extracting data. All SQL grading runs offline on CPU inside the image. The saved text is untrusted. Do not run it against a real database.

```bash
image=public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
docker pull --platform linux/amd64 "$image"
offline_replay() {
  docker run --rm --platform linux/amd64 --network none --read-only \
    --memory 3400m --cpus 3 --pids-limit 100 --cap-drop ALL \
    --security-opt no-new-privileges --tmpfs /tmp:rw,nosuid,nodev,noexec,size=160m \
    -e PYTHONPATH=/work -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
    -v "$PWD:/work:ro" -v "$PWD/replay-input:/inputs:ro" -w /work \
    "${mounts[@]}" --entrypoint python "$image" -m projects.eeg.lab.unified_replay /inputs "$@"
}
mounts=()
offline_replay > synthetic.json
offline_replay --weights-only > inventory.json
```

The default command regenerates the prompts and test tables, verifies training examples, then scores the six models on the new requests and both new fits on the earlier synthetic tests. The separate weight audit checks the recipes, trained steps, digests of stored tokenization records, message splits, adapter files and checkpoint receipts. The preflight before fitting recomputes tokenized inputs. The offline audit only verifies their stored record. It does not run inference.

The recording checks require independent local copies of the [imagery data](../transfer-study/MOTOR.md) and [oddball recordings](../transfer-study/EXTERNAL_ERP.md). See those protocols for filenames and preprocessing. These files are absent from the bundle. To include the recording tasks, motivating list-order test and small general probes, continue in the same Bash session.

```bash
mounts=(-v /path/to/motor:/motor:ro -v /path/to/oddballs:/oddballs:ro)
offline_replay --motor /motor --erp /oddballs > full.json
```

The model never sees the waveforms. It receives a schema, an analysis question and the definitions of the statistics. Scoring applies answers to locally constructed tables. Compare counts if preprocessing differs at machine precision.

## Train or regenerate

GPU work is separate and consumes compute. Use a fresh instance of the pinned image for each seed, one H200, empty writable /scratch and /checkpoints, the unmodified trainer under /workspace, and read access to the pinned model. The research source snapshot contains the projects, examples and documentation trees. Unpack it at /scratch/eeg-source without replacing the image trainer. Extract the verified model archive at /models. Place exactly the seven tokenizer and configuration files in the archived state/preflight.json under /tokenizer, fetched from mistralai/Ministral-3-3B-Instruct-2512-BF16 at ef287ce8b4b5f858eaf679e9d6402265beb8624f.

```bash
set -euo pipefail
cd /scratch/eeg-source
export PYTHONPATH=$PWD HF_HOME=/scratch/eeg-hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1
echo "22b192b0451d3c5f1e7ab726921b18398146df791138309a5cb014b233a57ec6  /workspace/scripts/training/sft.py" | sha256sum -c -
seed=42
arm="train$seed"
digest=$(sha256sum "/models/$arm/state/preflight.json" | cut -d' ' -f1)
python -m projects.eeg.lab.unified_fit /tokenizer "$seed" --train-with-preflight "$digest"
```

Repeat with seed 73 in another fresh instance. [The generator](../../../projects/eeg/lab/unified_fit.py) builds the conversations from scratch and verifies the locked fingerprints. The training data in the dataset archive include the 64 validation conversations with split name test. Earlier evaluation outcomes informed the recipe. The new panel was locked separately. Each recipe uses 768 updates. A fresh fit can yield different output bytes.

Generate responses into empty directories. For a retrained model set serving to /checkpoints/seed-$seed/serving. To regenerate the archived model's responses use the path below. In the original runs the transfer and oddball commands followed training, then we used independent jobs for the new panel, stress and primary requests. Each command uses its own Python process.

```bash
serving="/models/$arm/serving"
out="/output/$arm"
mkdir -p "$out" /output/fresh
python -m projects.eeg.lab.paired_transfer generate --serving "$serving" --root "$out"
python -m projects.eeg.lab.paired_oddball generate --serving "$serving" --answers "$out/oddball.jsonl"
python -m projects.eeg.lab.unified_panel generate --arm "$arm" --serving "$serving" --root /output/fresh
for panel in primary stress
do
  python -m projects.eeg.lab.unified_diagnostics generate --panel "$panel" --serving "$serving" --root "$out"
done
```

For each control, use the previous review bundle’s paired-models.tar.gz, verified against paired.sha256 and extracted at /prior and the same new panel. Only text and model weights are needed on the GPU.

```bash
for control in balanced bare syntax context
do
  python -m projects.eeg.lab.unified_panel generate --arm "$control" --serving "/prior/$control/serving" --root /output/fresh
done
```

For newly generated answers use the same isolated CPU container settings as above, replacing the input mount with /output mounted read-only at /inputs. Replace the module and its arguments with `projects.eeg.lab.unified_panel score --root /inputs/fresh` or `projects.eeg.lab.unified_diagnostics score --root /inputs/train42`. To recreate the interactive review, place extracted controls.tar.gz in the controls subfolder next to fresh, then use `projects.eeg.lab.unified_view /inputs/fresh /inputs/controls` and redirect standard output to explore.html. The viewer contains prompts and answers as inert text. It makes no network requests.

## Additional control runs

For [the two controls](../../../projects/eeg/lab/unified_controls.py), use the generation environment above with a clean /output/controls. The shared runner validates the primary checkpoint on disk at startup. Both control arms finish generating before any adapter is attached. The final adapter arm has no prompts. The two commands run independently.

```bash
mkdir -p /output/controls
for control in base base_demo
do
  python -m projects.eeg.lab.unified_controls generate --serving /models/train42/serving --root /output/controls --arm "$control"
done
```

For replay, verify controls.tar.gz against unified-controls.sha256 and extract it in a clean directory. Mount this directory read-only at /inputs in the same isolated CPU command. Replace the module and arguments with `projects.eeg.lab.unified_controls score --root /inputs`. Use `python -m projects.eeg.lab.unified_retention full.json` on the six-arm replay to count retained and newly solved blocks. That step only reads the summary.

The checked prompt lengths were 799–973 tokens for untuned and 3,710–3,884 for five-shot before the common 768-token response allowance. The image's Transformers build warned about tokenizer class and regex compatibility on the pinned local files. All arms keep the same original tokenizer settings. Changing tokenizer settings would require a new comparison.

## Wording diagnostic

Use the verified seed-42 checkpoint and a fresh output directory in the generation environment. The command checks the primary weight digest.

```bash
python -m projects.eeg.lab.unified_cross generate /output/crossed.jsonl --serving /models/train42/serving
```

To recheck the stored results, verify crossed.tar.gz against unified-cross.sha256 and extract it separately. Use its directory as the read-only /inputs mount in the offline CPU command and replace the module and arguments with `projects.eeg.lab.unified_cross score /inputs/crossed.jsonl`. Matrix rows index the 16 phrases, columns the first 16 scenarios, both starting at zero.

For a text-only check, use `python -m projects.eeg.lab.unified_errors fresh controls` with the extracted fresh and control directories. This checks literal template matches and two specific errors. Only the offline execution evaluator decides whether an answer is correct.


## Hosted model and reporting reminder checks

The following checks need no provider credentials. Place hosted.jsonl and clarified.jsonl from the dataset in replay-input. Verify the archives against the corresponding checksum files first. Extract unified-data.tar.gz into replay-input, and controls.tar.gz into replay-input/controls. Split the interleaved hosted answers into their original streams.

```bash
mkdir replay-input/hosted
awk 'NR % 2 == 1' replay-input/hosted.jsonl > replay-input/hosted/anthropic.jsonl
awk 'NR % 2 == 0' replay-input/hosted.jsonl > replay-input/hosted/openai.jsonl
```

Use these module names and arguments in place of `projects.eeg.lab.unified_replay /inputs` in the network-disabled container above. The first verifies and scores the original remote responses. The second pairs them with the unmodified local answers and the four new sets of cohort answers. The programs reconstruct model-specific payloads and verify request fingerprints before grading.

```text
projects.eeg.lab.unified_hosted /inputs/hosted
projects.eeg.lab.unified_clarity score /inputs /inputs/clarified.jsonl
```

The original payloads are defined in [unified_hosted.py](../../../projects/eeg/lab/unified_hosted.py). The [follow-up](../../../projects/eeg/lab/unified_clarity.py) defines the 384 new model requests. Its generate mode takes a nested serving directory and a new path for the 192 local responses. The other 192 are independent single completions from OpenRouter in Claude then GPT order. Regeneration would consume credits and could yield different hosted outputs. The immutable evidence is the saved text.
