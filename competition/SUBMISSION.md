# Can Qwen3-4B follow an EEG protocol when one detail changes?

**Team lead:** @kazumah1 · **Track** `ft-hf` · **Model** `Qwen/Qwen3-4B-Instruct-2507` · **Public branch** `ft-hf-eeg` · **Best use** Modal

[Interactive cases and writeup](https://huggingface.co/spaces/kazumah/halo-eeg-alpha) · [Adapter](https://huggingface.co/kazumah/halo-eeg-alpha) · [Data and model trajectories](https://huggingface.co/datasets/kazumah/halo-eeg-alpha) · [Reproduction](../agent-docs/eeg/transfer-study/JUDGE.md)

A researcher may ask for clean seconds or for clean windows. Confusing the two changes whether an EEG recording supports a result. We trained a rank-64 Halo LoRA on 128 scripted examples for 64 updates. It chooses the analysis and calls tools that compute the contrast. Each pair requires two correct submissions, including supported abstentions.

With the checklist on 24 synthetic recordings and three sampling seeds, the submitted adapter completed **69/72** pairs. Base completed **7/72** through tools and **53/72** with first-response JSON recovery. The earlier adapter completed **59/72**. Five recordings improved over the earlier adapter, one regressed and 18 tied. On a separate balanced challenge with 40 people, the submitted adapter completed 119/120 pairs against 62/120 for base with JSON recovery. Outcome selection limits generalization. The model can reverse a contrast. This is a research workflow with no clinical validation.

## Reproduction

```bash
python -m projects.eeg.transfer_study.judge --output /tmp/eeg-result
```

Use one H200 Docker host. We measured with an H200 server and separate local Halo scoring. Exact single-node runtime remains unmeasured. The [study](../agent-docs/eeg/transfer-study/README.md) separates this development work from the earlier sealed experiment, which Modal replayed. We reused Halo, Qwen, vLLM, MNE, NumPy, SciPy, PhysioNet EEGMMIDB and MMLU. See the manifest for attribution.

## Acknowledgment

- Rules read and accepted by: @kazumah1, 2026-12-02
