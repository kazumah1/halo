# Can Qwen3-4B follow an EEG protocol when one detail changes?

- Team lead: @kazumah1
- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use tracks: modal
- Branch of the public fork that holds the final code: ft-hf-eeg

[Interactive cases and writeup](https://huggingface.co/spaces/kazumah/halo-eeg-alpha) · [Adapter](https://huggingface.co/kazumah/halo-eeg-alpha) · [Data and model trajectories](https://huggingface.co/datasets/kazumah/halo-eeg-alpha) · [Reproduction](../agent-docs/eeg/transfer-study/JUDGE.md)

A researcher may ask for clean seconds or for clean windows. Confusing the two changes whether an EEG recording supports a result. We trained a rank-64 Halo LoRA on 128 scripted examples for 64 updates. It chooses the analysis and calls tools that compute the contrast. Each pair requires two correct submissions, including supported abstentions.

With the checklist on 24 synthetic recordings and three sampling seeds, the submitted adapter completed **69/72** pairs. Base completed **7/72** through tools and **53/72** with first-response JSON recovery. The earlier adapter completed **59/72**. Five recordings improved over the earlier adapter, one regressed and 18 tied. On a separate balanced challenge with 40 people, the submitted adapter completed 119/120 pairs against 62/120 for base with JSON recovery. Outcome selection limits generalization. The model can reverse a contrast. This is a research workflow with no clinical validation.

Two [training replicas](../agent-docs/eeg/transfer-study/REPLICATION.md) completed 62/72 and 72/72 on the original recordings. We kept seed 42. On [24 different synthetic recordings with new wording](../agent-docs/eeg/transfer-study/BLIND.md), it completed **65/72**, against **55/72** for base with JSON recovery and **63/72** for the earlier adapter. The two adapters chose both correct plans equally often. A parser tailored to this grammar also recovered every requested plan, but failed to cover the primary synthetic prompts.

## Reproduction

```bash
python -m projects.eeg.transfer_study.judge --output /tmp/eeg-result
```

Use one H200 Docker host. We measured with an H200 server and separate local Halo scoring. Exact single-node runtime remains unmeasured. The [study](../agent-docs/eeg/transfer-study/README.md) separates this development work from the earlier sealed experiment, which Modal replayed. The initial study used about $5.34 in prepaid credits and follow-up runs used about $3.34 more.

Built on [Halo](https://github.com/whitecircle/halo/tree/3a2f14edf675a35eb8330a781918df6909521524) · [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) · [Qwen3-30B teacher for the earlier adapter](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe) · [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) · [PhysioNet EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/) · [MNE](https://mne.tools/) · [NumPy](https://numpy.org/) · [SciPy](https://scipy.org/) · [vLLM](https://github.com/vllm-project/vllm).

## Acknowledgment

- Rules read and accepted by: @kazumah1, 2026-12-02
