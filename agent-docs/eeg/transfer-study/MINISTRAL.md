# Does the query training transfer to a second backbone?

This is a secondary experiment. The [varied Qwen study](VARIED.md) motivated the choice of task. Keep the same 1,024 synthetic training conversations and 64 validation conversations. Train one new LoRA from the untouched BF16 release of Ministral 3 3B Instruct 2512. Keep only step 256. No selection by test performance. The primary submission retains its existing adapter.

## Planned comparison

Run the untuned and trained Ministral models with the same analysis instructions. Include the untuned model with the same single worked example as the [Qwen comparison](VARIED.md). Compare plain wording with the complete sorted inventory of conditions, electrodes and feature labels. Use one greedy pass per condition with a 768-token generation cap. No tool calls, error feedback, answer selection or repairs.

The first endpoint is complete pairs on the [48 named synthetic pairs](PROGRAM_BLIND.md) in plain wording. Report both untuned controls, then the inventory comparison. The [60 previously used pairs](PROGRAM_EXTERNAL.md) from visual, auditory and motor tables are a separate diagnostic. Use the [same execution criterion](PROGRAM_SCORE.md) with raw SQL or a single complete code block. Both questions must return every required row correctly on both generated databases and, where applicable, on the measured table. Never execute generated SQL outside an isolated, resource-limited, offline container.

This comparison asks whether the training recipe helps relative to this backbone’s own controls. A greedy pass and the Qwen study’s three sampled passes use different decoding conditions. The task still reduces to filling parameters of one SQL template. See the [audit](VARIED_AUDIT.md) for shared concepts, training overlap and test reuse.

## Fixed fit

The [recipe](../../../examples/sft/ministral3/ministral-3b-eeg.yaml) pins `mistralai/Ministral-3-3B-Instruct-2512-BF16` at `ef287ce8b4b5f858eaf679e9d6402265beb8624f`. Following the [family guidance](../../models/ministral3.md), load the whole composite and use rank 64, alpha 128 on seven projections in each language layer. Keep the vision tower and projector frozen. Train with one H200, microbatch one, four accumulation steps, learning rate 0.0001, one epoch and training and data seeds 42. The [worker](../../../projects/eeg/lab/ministral_fit.py) calls stock Halo SFT.

Use the evaluator image in the [replay protocol](../release/evidence/replay-protocol.json) with the staged project as the working directory (see below). Mount a fresh writable `/scratch` on each run. At `/tokenizer`, mount just these seven files from the same pinned revision.

- `chat_template.jinja`, `config.json`, `generation_config.json`
- `special_tokens_map.json`, `tekken.json`, `tokenizer.json`, `tokenizer_config.json`

The CPU check needs no network or weights. It regenerates the [locked corpus](varied-lock.json), saves and reads the dataset, and verifies the exact supervised suffix for every row. Labels must contain only `[/INST]`, the complete SQL answer and `</s>`. An explicit system message avoids the default prompt’s changing date.

```bash
export PYTHONPATH="$PWD"
HF_HUB_OFFLINE=1 python -m projects.eeg.lab.ministral_fit --tokenizer /tokenizer --prepare-only
sha256sum /scratch/ministral/preflight.json
```

The pinned preflight SHA-256 is `66583220177110a008974772969d658b4fe9bb3dfa461117bfaee37b1b20c9c2`. It binds the recipe, seven tokenizer files, ordered conversations, token IDs and labels. Expect 155,422 supervised training tokens and 9,739 supervised validation tokens. The dataset stores validation as `test`. The named and recorded requests never enter this dataset.

For training, provide a new empty `/scratch`, a writable private `/checkpoints` and access to the base revision through an existing Hub cache or anonymous download. Start from the same checkout. The worker repeats the CPU checks before it launches SFT.

```bash
export PYTHONPATH="$PWD"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
python -m projects.eeg.lab.ministral_fit --tokenizer /tokenizer \
  --preflight-sha256 66583220177110a008974772969d658b4fe9bb3dfa461117bfaee37b1b20c9c2
```

Read `/checkpoints/seed-42/train.log` for trainer output. Expect `state/` to contain the recipe, preflight and trainer state. The serving directory holds the adapter and `checkpoint.json`. The worker checks the final step, language projection names and rank, then verifies copied adapter hashes before writing `complete.json`. Require the completion marker and matching hashes before inference. The serving bundle omits optimizer state.

### Keep the training script and library together

The H200 jobs used the public evaluator image's own `/workspace/scripts/training/sft.py` (SHA-256 `22b192b0451d3c5f1e7ab726921b18398146df791138309a5cb014b233a57ec6`) and its installed Halo package. To match this environment, stage only the project files, recipes and experiment documents into a clean `/work` folder. Keep both the checkout's `scripts` and `halo` directories off the import path inside that container.

```bash
# From the submission checkout on the host
STAGE="$(mktemp -d)"
git archive HEAD projects/eeg examples/sft agent-docs/eeg | tar -xf - -C "$STAGE"
# Mount "$STAGE" read-only at /work, set the working directory to /work and PYTHONPATH=/work.
```

The first launch paired the checkout script with the installed library and stopped before training because the library did not accept the script’s `checkpoint_probe` argument. We corrected the launch environment without changing the training data or hyperparameters.

[Read the measured outcomes](MINISTRAL_RESULTS.md) · [Regrade or regenerate](INDEPENDENT_REPLAY.md)
