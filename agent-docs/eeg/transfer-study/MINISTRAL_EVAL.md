# Does the query recipe work on another model family?

We froze this secondary check after the first query study and before reading varied-model scores. We use the same varied examples and [named requests](PROGRAM_BLIND.md) on a second architecture. This is a replication of a training procedure within a constrained SQL task. The submission stays on Qwen3-4B.

Compare [Ministral 3 3B Instruct BF16](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16/tree/ef287ce8b4b5f858eaf679e9d6402265beb8624f) without examples, with the fixed worked example, and with a rank-64 adapter fitted to all 1,024 varied examples. Keep the base and adapter in one Transformers process. Use the model's own template and one greedy pass with up to 768 generated tokens. Compare models within this run. Sampling, tokenizer, inference engine and architecture differ from the Qwen runs.

Primary measure is both queries correct on both hidden tables in the 48 named pairs, plain prompt. Repeat with a label inventory. Report the three reused external panels separately under both interfaces. Apply the same single-fence rule to all responses. Verified input file SHA-256 is `ae1de2d5250eff1a57c7e90eb25ad5368bf582899231a1321a73b479f62836d9`. It contains 1,296 requests and metadata, without participant rows or recorded values.

Generate the prompts locally from the supplementary data, run inference on the fitted checkpoint, then grade the saved text in the same [offline container](PROGRAM_REPRODUCE.md) with the evaluator module changed to `projects.eeg.lab.ministral_eval`. Never execute model SQL on the inference host.

```bash
python -m projects.eeg.lab.ministral_eval emit prompts.jsonl --root "$KIT/fixed"
python -m projects.eeg.lab.ministral_eval generate answers.jsonl --prompts prompts.jsonl --adapter /checkpoints/seed-42/serving/adapter
# Only in disposable offline scoring container
python -m projects.eeg.lab.ministral_eval score /out/ministral.json --answers /kit/ministral/answers.jsonl --root /kit/fixed
```
