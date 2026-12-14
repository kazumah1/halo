# Can Qwen3-4B follow an EEG protocol when one detail changes?

- Team lead: @kazumah1
- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use tracks: modal, openrouter
- Branch of the public fork that holds the final code: ft-hf-eeg

[Interactive cases and writeup](https://huggingface.co/spaces/kazumah/halo-eeg-alpha) · [Adapter](https://huggingface.co/kazumah/halo-eeg-alpha) · [Data and model trajectories](https://huggingface.co/datasets/kazumah/halo-eeg-alpha) · [Reproduction](../agent-docs/eeg/transfer-study/JUDGE.md)

How much clean EEG is enough to report a difference in alpha power? On the same recording, raising the minimum can turn a valid measurement into a case where the only correct answer is “too little data.”

We trained Qwen3-4B to choose the channels, quality checks, minimum duration and direction of comparison. Tools compute the power ratio. We used Halo for 64 updates on 128 scripted examples with a rank-64 LoRA and training seed 42.

## How much did the software fix?

Each of 24 synthetic recordings came with two requests. We changed the minimum, reversed the comparison or rephrased the question. Both answers had to be correct and supported by tool results. We used the same checklist and sampling seeds 1042, 1043 and 1044 for every model.

| Model and answer format | Pairs passed |
|---|---:|
| Untuned Qwen through tools | 7/72 |
| Untuned Qwen, also accepting its first standalone JSON answer | 53/72 |
| Earlier adapter through tools | 59/72 |
| Submitted adapter through tools | **69/72** |

Accepting JSON alone accounted for much of the apparent gain. In most of the pairs the adapter passed and the JSON client missed, untuned Qwen had already committed to the wrong plan. The submitted adapter still reversed one ratio on every run. Select **Sign error** in the [replay](https://huggingface.co/spaces/kazumah/halo-eeg-alpha) to see the request and tool output.

With [new wording](../agent-docs/eeg/transfer-study/BLIND.md), the gap narrowed to 65/72 versus 55/72 with JSON recovery and 63/72 for the earlier adapter. [Independent training runs](../agent-docs/eeg/transfer-study/REPLICATION.md) scored 62/72 and 72/72 on the original recordings. We kept seed 42. We have not tested clinical use.

## Reproduction

Run `python -m projects.eeg.transfer_study.judge --output-parent /tmp` from this checkout on one H200 Docker host. We used an H200 server and a separate local evaluator, so single-node runtime remains unmeasured. [Platforms, costs and controls](../agent-docs/eeg/transfer-study/README.md).

Built on [Halo](https://github.com/whitecircle/halo/tree/3a2f14edf675a35eb8330a781918df6909521524) · [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) · [Qwen3-30B teacher for the earlier adapter](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe) · [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) · [PhysioNet](https://physionet.org/content/eegmmidb/1.0.0/) · [MNE](https://mne.tools/) · [NumPy](https://numpy.org/) · [SciPy](https://scipy.org/) · [vLLM](https://github.com/vllm-project/vllm) · [MPI-LEMON](https://doi.org/10.15387/fcp_indi.mpi_lemon) · [OpenNeuro](https://doi.org/10.18112/openneuro.ds006018.v1.2.2) · [Ministral](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16/tree/ef287ce8b4b5f858eaf679e9d6402265beb8624f) · [Transformers](https://github.com/huggingface/transformers) · [PEFT](https://github.com/huggingface/peft) · [SQLite](https://www.sqlite.org/).

[Public post](https://x.com/kazumahakushi/status/2132382503583588370)

## Acknowledgment

- Rules read and accepted by: @kazumah1, 2026-12-02
