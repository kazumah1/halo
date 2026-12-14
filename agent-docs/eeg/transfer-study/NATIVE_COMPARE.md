# Can an untuned hosted model complete the same tool sequence?

This exploratory comparison reuses the 24 synthetic recording pairs from the [spectral transfer study](PROTOCOL.md). It complements the [single-response controls](FRONTIER.md). Those controls measure planning or arithmetic. Here the model must inspect the recording, check quality, commit the requested plan when appropriate and submit a result through the original tools. The evaluator, checklist v2, tasks, available observations and grading rules stay fixed.

Use one complete pass of GPT-5.4 through OpenRouter, four concurrent episodes and one sample per request. Compare with the seed 1042 checklist runs on the same 48 requests. Report individual successes and recordings for which both requests pass. Preserve abstentions, model mistakes and truncated turns. Do not repair model outputs or reroll failures. A shared task and a requested seed of 1042 do not imply identical sampling. Provider support for the seed, decoding settings, reasoning controls and token accounting can differ. Report actual provider settings separately. The prior local results were already available when this comparison was designed. It provides no fresh holdout or evidence of clinical performance.

## Offline evaluator

Run the Halo image with Docker networking disabled (`--network none`), a read-only checkout on the Python path, the original synthetic pilot mounted read-only at `/pilot`, a writable file exchange at `/queue` and a fresh writable output directory at `/out`. No provider keys belong in this container. Inside the image run the following command while a separate responder handles queue files.

```bash
python -m projects.eeg.lab.native_transport
```

The runner checks the synthetic digest from [isolation.json](isolation.json), verifies every file against the freeze and invokes the unchanged `projects.eeg.halo.evaluate` with `--checklist-control`. The local HTTP timeout is 195 seconds to accommodate a 180-second exchange. The local placeholder credential never enters the queue. No model checkpoint is mounted or attested by this command.

For each chat completion the runner hashes the exact request body with SHA-256 and atomically publishes `<digest>.request`. The responder should verify the digest, maintain the same messages and tool definitions, and atomically publish the raw completion JSON as `<digest>.reply` or signal a transport failure with `<digest>.error`. Keep files in place so identical requests reuse the same response. Isolate scripted rehearsal and actual inference in separate queues. Forward only the synthetic chat payload through a reviewed host client. Keep recordings, verifier specifications, local files and credentials out of provider messages. Capture the provider, returned model, applied settings, usage, finish reasons and any unsupported parameters on the host. A queue alone cannot establish who generated a reply.

A missing reply, error marker or malformed envelope yields a terminal HTTP 400. Other episodes can still finish. The runner reserves `run.json` for a clean exchange with all 48 expected episode IDs and no generation errors. Keep `checklist-results.json`, `checklist-trajectories.jsonl` and `run.json` together with the host log. An interrupted or scripted run cannot count as hosted evidence.

## Follow-up fixed after the first pass

Both the submitted adapter and GPT-5.4 passed 23 of the first 24 pairs in the first pass. They missed different recordings. To check variation, repeat twice with independent empty caches. Also run one pass on all 24 [new-wording pairs](BLIND.md), which have already been used to compare the local models. Preserve all outcomes. The provider receives the prompt, tools, completion limit and reasoning effort set to none. It receives **no seed**, temperature or top-p. The local Halo seed labels the Qwen run used for comparison. Hosted repeats are not paired random draws and do not create independent recordings.

Use the same mounts and set EEG_NATIVE_PASS to 1043 or 1044 for the repeat comparisons. For new wording mount the frozen blind pilot and set EEG_NATIVE_BLIND=1 with EEG_NATIVE_PASS=1042. The offline regrader accepts the corresponding --seed and --panel flags.
