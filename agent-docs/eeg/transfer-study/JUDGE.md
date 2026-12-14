# Reproduce the EEG planning study

Run from the checkout root on a Linux host with Python 3.12, Docker, an NVIDIA container runtime, one free H200 and enough disk space for both images, model weights and scratch files. The host launcher uses only the standard library. The evaluation module lives in the submission checkout. The upstream Halo base alone lacks this module. The base comparison runs Qwen with the adapter disabled in the same experiment. The default command starts both public Halo images from a Docker host. If already inside Halo, see [the separate server instructions](#inside-the-halo-image).

```bash
python -m projects.eeg.transfer_study.judge --output-parent /tmp
```

Each invocation creates a private, unique `eeg-*` directory and prints its path to standard error. Use a parent with space for the inputs and results. For a fixed location, replace `--output-parent /tmp` with `--output /tmp/eeg-result`. The named output directory must be new and outside the checkout.

This command downloads [the study packet](https://huggingface.co/datasets/kazumah/halo-eeg-alpha) and [the adapter](https://huggingface.co/kazumah/halo-eeg-alpha) anonymously. The [archive hash](kit.sha256), checkpoint receipts and protocol hash pin the bytes. It starts the pinned vLLM server, evaluates the base and both adapters on the same node, stops the server and grades the newly generated trajectories. The server sees tool messages and prompts. It receives neither the answer key nor the pair assignments.

Read `summary.json` for checklist pair counts. The primary synthetic panel has 24 recordings, two requests each, sampled with seeds 1042, 1043 and 1044. Both requests must pass within the same seed. The native counts use the submission tool. The separate first-JSON counts also accept a valid standalone submission before a reminder. The adapter comparison uses the native counts. See `results/synthetic.json` for all prompts, including ordinary prompting, the per-recording trials and uncertainty estimates, and `results/archives` for fresh traces. Differences in batching may affect generation. The original measurement used a remote H200 server and local Halo evaluators, as described in [execution details](REPRODUCE.md#execution-details).

## Additional checks

- Append `--panel real`, `--panel filtered` or `--panel balanced` to select one of the human recording panels.
- Append `--check-only` to verify inputs on CPU without inference. Append `--audit` instead to regrade the archived responses offline after staging. The audit checks reproducibility of the grading only.
- To use previously downloaded files, add `--local-dir DIRECTORY`. Place `kit.tar.gz`, `adapter_config.json`, `adapter_model.safetensors` and `checkpoint.json` directly in that directory. CPU audits with the evaluator image already cached require no network access in this mode.
- Use `--fresh-seed` in a full Git clone to generate 24 new paired recordings with the [wording challenge](BLIND.md) templates. Choose an unused nonnegative integer. This checks the generated inputs against the training exports and the packaged panels, then scores all three models with the checklist. The resulting `inputs/cohorts/blind/isolation.json` contains overlap counts and the maximum word-set Jaccard similarity to the new training rows. The language patterns repeat across seeds. No archived score is available for new items.

```bash
python -m projects.eeg.transfer_study.judge --fresh-seed 942378 --output /tmp/eeg-fresh
python -m projects.eeg.transfer_study.judge --retrain --seed 42 --output /tmp/eeg-training
```

Retraining checks the preflight digest, split contents and Halo recipe before running 64 updates. The new serving bundle and its own receipt land under `seed-42/step-64/serving`. The published replay remains pinned to the original release weights. See [training details](REPRODUCE.md#repeat-training) to regenerate the inputs and inspect the configuration.

## Evaluate a retrained checkpoint

After the seed-42 training command above, use the complete step directory. Run the command twice to compare the original and fresh requests. Each invocation collects new responses from the base, earlier adapter and retrained adapter.

```bash
snapshot=/tmp/eeg-training/seed-42/step-64
python -m projects.eeg.transfer_study.judge --retrained "$snapshot" --output-parent /tmp
python -m projects.eeg.transfer_study.judge --retrained "$snapshot" --fresh-seed 942378 --output-parent /tmp
```

Use a fresh seed you have not examined. If you already used 942378 in the example above, choose another number. Add `--check-only` to check the inputs without running the server. The retrained path rejects archived scores. It checks the completion marker, seed, step, base model, revision, training configuration, split fingerprints and adapter file hashes. For a run trained inside Halo, preserve its absolute training directory so the two paths in its configuration still match. The server gets only the serving files, never the optimizer state. Compare `retrained_receipt_sha256` in the new `summary.json` against the final receipt printed during training. These checks establish consistency with your own run. They cannot attest how an arbitrary third-party snapshot was trained. Omitting `--retrained` always selects the pinned release checkpoint.

## Inside the Halo image

For deployments without a Docker socket, start the server separately. Run the command below on the host, then execute the printed Docker command there. It binds the server to loopback and loads both verified study adapters.

```bash
python -m projects.eeg.transfer_study.judge --print-server-command --output /tmp/eeg-server
```

Once the server is ready, run the evaluator in the pinned Halo image with host networking and the checkout as working directory. The image needs permission to create the temporary `/pilot` alias and the `/locked` adapter paths. Stop the server after scoring. The CPU audit and training commands also accept `--inside` and do not need a server. For retrained scoring, pass the same `--retrained` snapshot to the host preparation and the in-image evaluator, with the snapshot mounted read-only in the latter.

```bash
python -m projects.eeg.transfer_study.judge --inside --output /tmp/eeg-score
```

## Wording challenge and training replicas

For the fixed new wording, use `--panel blind`. The launcher checks the separate wording archive against its SHA-256 digest before reading any cases. Add `--audit` for a CPU-only regrade. The distinct `--fresh-seed` path regenerates recordings and checks training isolation before scoring.

To regrade both independent training runs, download replicas.tar.gz from the dataset repository. Start with the inputs directory created by the synthetic audit as KIT. In a clean copy of that directory, verify the supplement and unpack it. Run from the checkout root in the Halo environment.

```bash
sha256sum -c agent-docs/eeg/transfer-study/replicas.sha256
tar -xzf replicas.tar.gz -C "$KIT"
python -m projects.eeg.transfer_study.replications "$KIT" 43 /tmp/seed43.json
python -m projects.eeg.transfer_study.replications "$KIT" 44 /tmp/seed44.json
```

This verifies the weights and that only the two seed settings changed. It matches each new trial to the original controls. To retrain either model independently, change the training seed and use a fresh output directory in the retraining command above.

Use the pinned Linux Halo image for all regrades, including both replication commands. We reproduced a last-decimal difference in a spectral tool result on macOS. The replay verifier compares tool replies exactly, so a host Python environment can reject an otherwise intact archive. The audit does not round results or relax that check.

## Independent recording source

The [LEMON study](LEMON.md) uses a separate [pinned supplement](lemon.sha256) with 24 people. To regrade saved responses, use the same command with the LEMON panel and audit mode. To run inference, remove the audit flag.

```bash
python -m projects.eeg.transfer_study.judge --panel lemon --audit --output /tmp/lemon-archive
```
