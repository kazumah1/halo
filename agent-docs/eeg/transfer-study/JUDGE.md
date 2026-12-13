# Reproduce the EEG planning study

Run from the checkout root on a Linux host with Python 3.12, Docker, an NVIDIA container runtime, one free H200 and enough disk space for both images, model weights and scratch files. The host launcher uses only the standard library. Each command takes a different, nonexistent output directory outside the repository.

```bash
python -m projects.eeg.transfer_study.judge --output /tmp/eeg-result
```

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

## Inside the Halo image

For deployments without a Docker socket, start the server separately. Run the command below on the host, then execute the printed Docker command there. It binds the server to loopback and loads both verified study adapters.

```bash
python -m projects.eeg.transfer_study.judge --print-server-command --output /tmp/eeg-server
```

Once the server is ready, run the evaluator in the pinned Halo image with host networking and the checkout as working directory. The image needs permission to create the temporary `/pilot` alias and the `/locked` adapter paths. Stop the server after scoring. The CPU audit and training commands also accept `--inside` and do not need a server.

```bash
python -m projects.eeg.transfer_study.judge --inside --output /tmp/eeg-score
```
