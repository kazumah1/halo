# Fixed adapter follow-up

This is a supplemental development experiment. The 53-case evaluation and the separate 72-recording holdout remain unchanged.

We chose the step-24 adapter from training seed 42 because it is the first checkpoint in the submitted recipe. We hold its weights fixed. Run the base, the adapter and the base with the previously locked v2 checklist at each of sampling seeds 1042, 1043 and 1044. Use the same v4 evaluator, temperature 0.2, one sample per request and native submission requirement. No retries of individual examples. Stop and report incomplete evidence if an arm loses episodes.

The generator uses SHA-256 of the UTF-8 string `halo-eeg-fresh-fixed-v1:20261213` as its deterministic key. Use eight recordings per relation, two requests per recording, all 48 requests. We checked the new data against all 40 exported examples before inference. [Input hashes and overlap counts](evidence/fixed-isolation.json)

Count success only if **both** requests on a recording pass. Report the paired change from base to adapter across all 24 recordings, averaging sampling repetitions within recording and bootstrapping whole recordings within relation. Secondary outcomes are success without a reminder, reaching the correct decision, and performance against the checklist. Also test a client that attempts to submit the first standalone JSON answer verbatim or with context defaults. Report its successes and losses separately. This tests whether a simple client can recover the gain. It does not change the native grader.

The three sampling repetitions give 72 pair outcomes per arm, with 24 independent recordings. These are new synthetic signals from the same generator family. Reused templates and generator assumptions limit what the result can say about generalization.

## Reproduce the fixed-adapter experiment

Use a full checkout with Git history on the x86_64 Linux Docker host described in [reproduction](reproduction.md). Set `MODEL_DIR` to the downloaded model snapshot containing the three `seed-*/serving` directories. Choose a new `SCRATCH` outside the checkout and the model tree. Generation uses the pinned Linux Halo image. Host math libraries can round the spectrum differently in the last decimal place, which changes byte hashes.

```bash
python3 -m projects.eeg.halo.replay_fixed --model "$MODEL_DIR" --scratch "$SCRATCH"
```

Add `--check-only` to generate the 48 requests and check their dataset, pairing, adapter and recording identities without starting the GPU. Reruns use a new scratch directory. The full launcher starts the pinned vLLM server, runs nine arms and writes `report.json` plus the native archives. All three adapters are mounted to match the serving configuration. The experiment selects only the base alias and the seed-42 adapter. The model receives the request and tool replies. The verifier and pair membership stay with the evaluator.

The original scoring setup uses a protected Hugging Face Jobs server and a separate local Halo evaluator. The one-host launcher uses the same serving and evaluation images over a private Docker network. The two setups have different startup costs.

## Observed outcomes

We recorded this design at `bc7eceea` before scoring. All nine archives passed the identity and completeness checks. There were 432 episodes and zero infrastructure losses. The 24 recordings had no exact matches on the six training comparisons. Seven requests out of 48 reached 0.80 character similarity to an exported goal, none reached 0.90 and the highest was 0.818.

| Sampling seed | Base pairs | Adapter pairs | Checklist pairs |
| --- | ---: | ---: | ---: |
| 1042 | 10/24 | 19/24 | 1/24 |
| 1043 | 9/24 | 19/24 | 0/24 |
| 1044 | 7/24 | 17/24 | 1/24 |
| All | 26/72 | 55/72 | 2/72 |

After averaging over sampling seeds within recording, the adapter won on 13 recordings, tied on ten and lost on one. Its advantage was 40.3 percentage points (95% interval +26.4 to +54.2, 10,000 bootstrap resamples of whole recordings stratified by relation). The two-sided exact sign test on the 14 non-ties gives p = 0.00183. These statistics describe variation across the generated recordings for this checkpoint.

| Episodes out of 144 | Base | Adapter | Checklist |
| --- | ---: | ---: | ---: |
| Accepted by tool | 92 | 127 | 28 |
| Accepted without a reminder | 31 | 127 | 28 |
| Correct decision reached | 113 | 141 | 132 |
| Truncated | 0 | 14 | 1 |
| Accepted by verbatim client without reminder | 35 | 127 | 132 |
| Accepted by context client with reminder | 99 | 127 | 132 |

The context client with recovery gained seven base successes and 104 checklist successes and lost none relative to the original tool grades. It left the adapter unchanged. By pair, that made 31 for the base, 55 for the adapter and 60 for the checklist. The checklist also got 60 with the verbatim client alone. Its advantage over the adapter remains uncertain. [All counts, paired differences and archive hashes](evidence/fixed-report.json)

Fourteen of the 17 adapter errors were truncated attempts to submit an abstention on a stricter minimum. The other three were the same wrong plan on pair 01, request B, at every seed. The failure analysis is exploratory.

## A replication with unseen requests

To generate another 24 recordings and 48 requests, choose an integer seed other than 20261213 before inspecting any outcomes. Keep the model and three sampling seeds fixed. Use a new scratch directory.

```bash
python3 -m projects.eeg.halo.replay_fixed --model "$MODEL_DIR" --scratch "$NEW_SCRATCH" --fresh-seed "$NEW_SEED"
```

The seed controls the recording and request generator. Each run writes `design.json` with six overlap counts against the [40-row exclusion index](evidence/export-hashes.json). Each list contains unique SHA-256 digests of the UTF-8 string representation of each field. For goals we lowercase and collapse whitespace first. Task and lineage identifiers, generator seeds, signal digests and fingerprints come from the original training collection. The index contains no raw recordings. Any exact overlap stops the run before inference. Save and disclose any rejected seeds. This check does not detect all similar wording or shared assumptions of the generator.

Without `--fresh-seed`, the launcher also requires the original dataset and pair hashes. A new draw never replaces the original result. The viewer below only accepts the original 24 recordings.

## Inspect the saved actions

[Open the paired viewer](pair-explorer.html) in a browser after downloading the HTML file. It works offline. Select the scoring rule, sampling seed and recording. The dots show whether both requests passed for each model. The actions and grades underneath come from the original episodes. The JSON client is a counterfactual replay on those episodes.

To rebuild the viewer from a completed replication of the original inputs, run the following from the release checkout. Use a new output directory. The optional JSONL export contains only the user, assistant and tool turns for the 288 base and adapter runs, plus display labels and grades. It excludes system messages, provider metadata and the internal verifier.

```bash
mkdir "$VIEW"
docker run --rm --network none --platform linux/amd64 \
  -v "$PWD:/work:ro" -w /work -v "$SCRATCH:/scratch:ro" -v "$VIEW:/view" \
  --entrypoint python public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5 \
  -B -m projects.eeg.halo.explorer --scratch /scratch --output /view/pair-explorer.html \
  --trajectories /view/trajectories.jsonl
```
