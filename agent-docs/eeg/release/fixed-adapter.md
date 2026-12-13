# Fixed adapter follow-up

This is a supplemental development experiment. The 53-case evaluation and the separate 72-recording holdout remain unchanged.

We chose the step-24 adapter from training seed 42 because it is the first checkpoint in the submitted recipe. We hold its weights fixed. Run the base, the adapter and the base with the previously locked v2 checklist at each of sampling seeds 1042, 1043 and 1044. Use the same v4 evaluator, temperature 0.2, one sample per request and native submission requirement. No retries of individual examples. Stop and report incomplete evidence if an arm loses episodes.

The generator uses SHA-256 of the UTF-8 string `halo-eeg-fresh-fixed-v1:20261213` as its deterministic key. Use eight recordings per relation, two requests per recording, all 48 requests. We checked the new data against all 40 exported examples before inference. [Input hashes and overlap counts](evidence/fixed-isolation.json)

Count success only if **both** requests on a recording pass. Report the paired change from base to adapter across all 24 recordings, averaging sampling repetitions within recording and bootstrapping whole recordings within relation. Secondary outcomes are success without a reminder, reaching the correct decision, and performance against the checklist. Also test a client that attempts to submit the first standalone JSON answer verbatim or with context defaults. Report its successes and losses separately. This tests whether a simple client can recover the gain. It does not change the native grader.

The three sampling repetitions give 72 pair outcomes per arm, with 24 independent recordings. These are new synthetic signals from the same generator family. Reused templates and generator assumptions limit what the result can say about generalization.
