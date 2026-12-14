# Reproduce the first query study

This study has its own adapter and results. The [primary judge command](JUDGE.md) remains separate. The [protocol](PROGRAM.md), [input lock](program-lock.json), [grading rules](PROGRAM_SCORE.md) and [results](PROGRAM_RESULTS.md) cover the first query study.

## Regrade the saved answers

Use Bash from the checkout root on Linux with Docker. Set `KIT` to the absolute path of the extracted research files containing both `fixed/` and `program/`. The only shared data needed from the direct study are `fixed/{visual,auditory,motor}.jsonl`. Pull the evaluator image before disconnecting the network. The queries are untrusted model output. Run them only in a disposable offline container with the limits below and a new output directory. Keep credentials, live databases and the Docker socket outside the container.

```bash
set -eu
ROOT="$PWD"
DOC="$ROOT/agent-docs/eeg/transfer-study"
IMG=public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
BUNDLE="$KIT/program/candidate/serving"
ALIAS="eeg-sft-$(sha256sum "$BUNDLE/checkpoint.json" | cut -d' ' -f1)"
OUT="$(mktemp -d)"
(cd "$KIT" && sha256sum -c "$DOC/program.sha256")
docker pull "$IMG"

score_queries() {
  docker run --rm --network none --platform linux/amd64 --memory 1900m \
    --pids-limit 80 --cpus 2 --read-only --cap-drop ALL --security-opt no-new-privileges \
    --tmpfs /tmp:rw,nosuid,nodev,noexec,size=64m -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTHONPATH=/work -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -w /work -v "$ROOT:/work:ro" -v "$KIT/fixed:/fixed:ro" \
    -v "$KIT/program:/program:ro" -v "$OUT:/out" --entrypoint python "$IMG" \
    -m projects.eeg.lab.program_run score /fixed "$ALIAS" "$@"
}
score_queries /program/responses/answers.jsonl --hosted /program/hosted.jsonl \
  --output /out/program.json
cmp "$OUT/program.json" "$DOC/results/program.json"
```

The [runner](../../../projects/eeg/lab/program_run.py) verifies measured inputs, prompts, sampling settings and output keys. The hash list binds the original adapters, training inputs and answers. The regrade checks 2,592 local and 576 hosted responses. Inspect `fence.synthetic.comparisons` for the paired intervals. A match verifies grading of saved answers. It cannot prove which server produced them.

## Inspect the feature errors without running SQL

With Python 3.12, NumPy and Requests, run this in the same host shell. It counts literal strings in the first trained arm using its observed formatting. This diagnostic is specific to that arm and plays no part in the score.

```bash
python - "$KIT" <<'PY'
import json, re, sys
from collections import Counter
from pathlib import Path
from projects.eeg.lab.program_run import design

kit = Path(sys.argv[1])
cases = {c["id"]: c for group in design(kit / "fixed") for c in group}
counts = Counter()
with (kit / "program/responses/answers.jsonl").open() as archive:
    for row in map(json.loads, archive):
        if row["arm"] != "program":
            continue
        c = cases[row["id"]]
        features = re.findall(r"feature = '([^']+)'", row["text"])
        conditions = re.findall(r"condition = '([^']+)'", row["text"])
        assert features
        valid_label = bool(set(features).intersection(c["features"]))
        ordered = conditions == [c["first"], c["second"]]
        counts[("recorded" if "rows" in c else "synthetic", valid_label, ordered)] += 1
print(counts)
PY
```

Expect 360 recorded queries with no valid feature and correctly ordered conditions. The synthetic queries have 285 with both checks passing and three with only the feature check passing.

## Collect new responses

Use a Docker host with a supported GPU and the same shell variables. The study used one H200. This host command loads the base and program adapter from the [pinned serving configuration](../release/evidence/replay-protocol.json). It serves only on loopback. The original run used an authenticated Hugging Face Jobs endpoint. The command below reproduces model arguments locally, with the archive mounted read-only.

```bash
python - "$BUNDLE" "$ALIAS" <<'PY'
import json, subprocess, sys
from pathlib import Path
bundle, alias = sys.argv[1:]
protocol = json.loads(Path("agent-docs/eeg/release/evidence/replay-protocol.json").read_bytes())
image, _, executable, *args = protocol["server_argv"]
args = args[:args.index("--lora-modules") + 1]
args.append(alias + "=/locked/program/serving/adapter")
subprocess.run([
    "docker", "run", "--rm", "--detach", "--name", "eeg-query-study",
    "--gpus", "1", "--ipc", "host", "-p", "127.0.0.1:8000:8000",
    "-e", "HF_HUB_DISABLE_IMPLICIT_TOKEN=1", "-e", "VLLM_ALLOW_RUNTIME_LORA_UPDATING=0",
    "-v", bundle + ":/locked/program/serving:ro", "--entrypoint", executable, image, *args
], check=True)
PY
```

Wait for `http://127.0.0.1:8000/v1/models` to list `eeg-base` and the full adapter alias. Use a new file for each collection. Stop the server when finished, including after an interruption.

```bash
SEED=312729
python -m projects.eeg.lab.program_run collect "$KIT/fixed" "$ALIAS" \
  "$OUT/fresh.jsonl" --seed "$SEED"
docker stop eeg-query-study
score_queries /out/fresh.jsonl --seed "$SEED" --output /out/fresh.json
```

Changing `SEED` changes the synthetic cases. It retains the same language patterns, recorded panels and sampling seeds 1042, 1043 and 1044. Generation uses 32 workers, temperature 0.2, top-p 1 and at most 768 tokens. Exact text can vary with hardware and scheduling.

The fresh command makes no hosted calls. To inspect the exact synthetic-only OpenRouter payloads, run the following offline. No credentials are needed. Each line is the request key and body in archive order. The [provider settings](../../../projects/eeg/lab/frontier.py) request zero retention and disable provider fallback. The query study overrides the token limit to 768. No sampling seed was sent for either hosted model. The original three passes reported 4.0813395 USD of combined usage. Sending requests again would use additional credit.

```bash
python - > "$OUT/hosted-requests.jsonl" <<'PY'
from projects.eeg.lab import program_run as p
import json
requests = list(p.hosted())
assert p.task.fingerprint(requests) == json.loads(p.LOCK.read_bytes())["hosted"]
for request in requests:
    print(p.task.encode(request))
PY
```

## Repeat the Halo training

Use the evaluator image with one GPU, the checkout at `/work`, fresh writable `/scratch` and `/checkpoints`, and the tokenizer and configuration for `Qwen/Qwen3-4B-Instruct-2507` revision `cdbee75f17c01a7cc42f958dc650907174af0554` at `/tokenizer`. Provide the pinned base weights through cache or download. The preflight executes only trusted training references. It checks the export and confirms that all 157,170 training assistant tokens and 9,780 validation assistant tokens survive the Halo collator.

```bash
set -eu
cd /work
export PYTHONPATH=/work
python -m projects.eeg.lab.program_train /scratch/export
python -m projects.eeg.lab.preflight /scratch/export /tokenizer /scratch/eeg-dataset --program
python -m projects.eeg.halo.sft_worker --dataset /scratch/eeg-dataset \
  --preflight-sha256 c1b86072f686302c9cb965033b3e8baa8b0cb108570c03a2b3fb369c6c85e338 \
  --run-dir /scratch/eeg-sft --durable /checkpoints/seed-42 \
  --seed 42 --steps 256 --save-every 256
```

The [recipe](../../../examples/sft/qwen3/qwen3-4b-eeg-lora.yaml) uses rank 64, alpha 128, a learning rate of 0.0001 and batch size one. The worker overrides accumulation to four steps for this run. The training and validation generators use seeds 951473 and 158349. The worked example uses seed 302. Inspect the resolved settings in `program/candidate/state/training.yaml`. For a retrained run, set `BUNDLE` to the host path for `/checkpoints/seed-42/step-256/serving` and recompute `ALIAS` from its own receipt before launching the server. Keep the original release files intact.

### Keep the training script and library together

The H200 jobs used the public evaluator image's own `/workspace/scripts/training/sft.py` (SHA-256 `22b192b0451d3c5f1e7ab726921b18398146df791138309a5cb014b233a57ec6`) and its installed Halo package. To match this environment, stage only the project files, recipes and experiment documents into a clean `/work` folder. Keep both the checkout's `scripts` and `halo` directories off the import path inside that container.

```bash
# From the submission checkout on the host
STAGE="$(mktemp -d)"
git archive HEAD projects/eeg examples/sft agent-docs/eeg | tar -xf - -C "$STAGE"
# Mount "$STAGE" read-only at /work, set the working directory to /work and PYTHONPATH=/work.
```
