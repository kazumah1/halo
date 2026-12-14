# Can Qwen3-4B follow an EEG protocol when one detail changes?

- Team lead: @kazumah1
- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use tracks: modal, openrouter
- Branch of the public fork that holds the final code: ft-hf-eeg

[Interactive cases and writeup](https://huggingface.co/spaces/kazumah/halo-eeg-alpha) · [Adapter](https://huggingface.co/kazumah/halo-eeg-alpha) · [Data and model trajectories](https://huggingface.co/datasets/kazumah/halo-eeg-alpha) · [Reproduction](../agent-docs/eeg/transfer-study/JUDGE.md)

A researcher may ask for clean seconds or for clean windows. Confusing the two changes whether an EEG recording supports a result. We trained a rank-64 Halo LoRA on 128 scripted examples for 64 updates. It chooses the analysis and calls tools that compute the contrast. Each pair requires two correct submissions, including supported abstentions.

With the checklist on 24 synthetic recordings and three sampling seeds, the submitted adapter completed **69/72** pairs. Base completed **7/72** through tools and **53/72** with first-response JSON recovery. The earlier adapter completed **59/72**. Five recordings improved over the earlier adapter, one regressed and 18 tied. On a separate balanced challenge with 40 people, the submitted adapter completed 119/120 pairs against 62/120 for base with JSON recovery. Outcome selection limits generalization. The model can reverse a contrast. This is a research workflow with no clinical validation.

Two [training replicas](../agent-docs/eeg/transfer-study/REPLICATION.md) completed 62/72 and 72/72 on the original recordings. We kept seed 42. On [24 different synthetic recordings with new wording](../agent-docs/eeg/transfer-study/BLIND.md), it completed **65/72**, against **55/72** for base with JSON recovery and **63/72** for the earlier adapter. The two adapters chose both correct plans equally often. A parser tailored to this grammar also recovered every requested plan, but failed to cover the primary synthetic prompts.

On [24 participants in MPI-LEMON](../agent-docs/eeg/transfer-study/LEMON.md), the adapter completed 72/72 pairs versus 46/72 with JSON recovery and 71/72 for the earlier adapter. [GPT-5.4](../agent-docs/eeg/transfer-study/NATIVE_COMPARE.md) matched our 69/72 on synthetic recordings with different errors and decoding settings. This supports using a small model with these tools. It leaves open how well it would handle a new analysis family.

Separate query adapters tested whether a researcher could specify a group analysis in free text without sending participant values to the model. [Changing the label inventory](../agent-docs/eeg/transfer-study/VARIED_RESULTS.md) explained a large transfer failure. [New prose](../agent-docs/eeg/transfer-study/NOTES_RESULTS.md) exposed where the frozen parser broke. These are supplementary studies. The judge command evaluates the tool adapter.

Two [additional adapters](../agent-docs/eeg/transfer-study/PARITY.md) trained on complementary halves of the protocol settings. With the checklist, they solved 96/96 held-out and 96/96 familiar requests. Base solved 12/96 through tools and 92/96 with JSON recovery. Without the checklist, the two adapters succeeded on 96/96 held-out requests and 96/96 familiar ones. On this shorter prompt the base scored 12/96 with first-response JSON recovery alone and 63/96 when reminders were allowed. Both adapters finished every request without reminders. The short prompt was a follow-up on the same 16 supported recordings. These are request counts. The primary result counts pairs.

## Platforms used

Hugging Face Jobs ran the Halo training and protected H200 inference. The Hub and Space host the checkpoints, data and interactive writeup. Modal independently replayed the earlier sealed study on one H200 and a CPU evaluator for 11 minutes 37 seconds at $0 billed. OpenRouter supplied 3,168 synthetic-only calls to GPT-5.4 and Claude Sonnet 4.6 for tool, table and SQL controls ($13.71 reported). See the [article](../agent-docs/eeg/transfer-study/README.md) for the breakdown and the distinct adapters used in the supplemental studies. The prepaid Hugging Face balance fell by about $9.34 during the additional recording, table, SQL and single-pass replication studies. This is an account change across overlapping runs.

The complementary split used two additional 64-step Halo fits and three inference jobs on single prepaid H200s, including a retry for one interrupted seed. One further attempt stopped before inference while fetching the image.

## Reproduction

```bash
python -m projects.eeg.transfer_study.judge --output-parent /tmp
```

Run from this submission checkout on one H200 Docker host. From inside the public Halo image, first start the pinned vLLM server as described in the [image instructions](../agent-docs/eeg/transfer-study/JUDGE.md) and add `--inside`. We measured with an H200 server and separate local Halo scoring. Exact single-node runtime remains unmeasured. The [study](../agent-docs/eeg/transfer-study/README.md) separates this development work from the earlier sealed experiment, which Modal replayed. The initial study used about $5.34 in prepaid credits and follow-up runs used about $3.34 more.

Built on [Halo](https://github.com/whitecircle/halo/tree/3a2f14edf675a35eb8330a781918df6909521524) · [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) · [Qwen3-30B teacher for the earlier adapter](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe) · [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) · [PhysioNet EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/) · [MNE](https://mne.tools/) · [NumPy](https://numpy.org/) · [SciPy](https://scipy.org/) · [vLLM](https://github.com/vllm-project/vllm).

Additional sources include [MPI-LEMON](https://doi.org/10.15387/fcp_indi.mpi_lemon), [OpenNeuro](https://doi.org/10.18112/openneuro.ds006018.v1.2.2) and [Ministral](../agent-docs/eeg/transfer-study/MINISTRAL.md). [Research files and commands](../agent-docs/eeg/transfer-study/RESEARCH.md).

[Public post](https://x.com/kazumahakushi/status/2132382503583588370)

## Acknowledgment

- Rules read and accepted by: @kazumah1, 2026-12-02
