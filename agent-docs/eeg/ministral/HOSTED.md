# Hosted comparison on the same 32 pairs

We saw the [confirmation results](../transfer-study/CONFIRM_RESULTS.md) before adding this control. Freeze [all 128 requests](../transfer-study/hosted-confirm-lock.json) first. Use one pass each of GPT-5.4 with reasoning effort none and Claude Sonnet 4.6 at temperature 0.2. Use the same 64 synthetic questions, full inventory, no example and 768 generated tokens as the trained model. Send only synthetic task text through OpenRouter with zero retention, data collection denied and provider fallbacks disabled. Keep the first returned completion including truncations. Only transient service failures may retry.

Report all pairs and individual requests under the original execution rule accepting a single complete SQL code block. Also report raw SQL without removing fences. Compare descriptively with the first local pass (1042) and show all three local passes. The hosted APIs use different decoding. This check cannot establish a model ranking. It will have no effect on training, model selection, primary endpoints or grading.

## Results

| Method | Both requests | Requests | Both, raw SQL | Truncated requests |
|---|---:|---:|---:|---:|
| Trained Ministral 3B, seed 1042 | 29/32 | 59/64 | 29/32 | 0 |
| Claude Sonnet 4.6 | 29/32 | 60/64 | 21/32 | 0 |
| GPT-5.4 | 30/32 | 62/64 | 30/32 | 1 |

At seeds 1043 and 1044 the trained model completed 29 and 30 pairs, with 59 and 60 correct requests respectively. None of the 192 trained responses needed fence removal. Fourteen Claude responses used a single code block. Removing the wrapper lets us evaluate the query independently of that formatting choice. The original primary grader already accepted that wrapper.

OpenRouter reported $0.865395 across 128 synthetic-only requests. The returned model IDs were `anthropic/claude-sonnet-4.6` via Amazon Bedrock and `openai/gpt-5.4` via OpenAI. Each had one pass with its own decoding settings and no repair. These results support the feasibility of the smaller model for this narrow task. The sample cannot establish equivalence or comparative serving costs.

From the repository root, use the same pinned Docker image as for the [primary replay](README.md). The offline scorer regenerates and verifies the request hashes before grading the [saved completions](hosted.jsonl). This does not require any API keys or credits.

```bash
python -m projects.eeg.lab.ministral_judge --hosted-answers agent-docs/eeg/ministral/hosted.jsonl > hosted-replay.json
cmp hosted-replay.json agent-docs/eeg/ministral/hosted-results.json
```

[Machine report](hosted-results.json) · [Locked request generator](../../../projects/eeg/lab/ministral_hosted.py)
