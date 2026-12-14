# Can a model recombine familiar choices?

The main 128-example adapter saw all 16 configurations. Its fresh-recording score cannot settle this. The following experiment is supplemental with no effect on checkpoint selection.

Encode four bits for occipital rather than posterior leads, eyes open first, applying supplied flags, and requiring 20 rather than 10 clean windows. Split all 144 demonstrations by the parity of their sum before reserving eight training lineages for validation in each half. This covers every three-way combination in each half while reserving every four-way combination in the other half. Both units survive in every training setting. The two folds contain different recordings, and validation is separate from gradient updates.

From the unmodified Qwen base train two adapters. Keep seed 42, rank 64 and step 64 with four demonstrations per update. Each sees 64 demonstrations four times, twice the exposure per item of the full-data model. Run the stock Halo SFT worker on the same pinned image and preflight procedure as the [training run](REPRODUCE.md) with 8 validation lineages. The training inputs come from:

```bash
python -m projects.eeg.transfer_study.parity export parity --validation-lineages 8
```

Freeze a fresh panel of 16 supported synthetic recordings with supplied flags, each tested in both directions. Every setting occurs twice. Use checklist v2 and seeds 1042–1044 with the same tools. For each request compare the model that saw that configuration to the model that did not. Each model sees one familiar and one held-out request per recording. Primary outcome is native success on held-out requests, compared with familiar requests, native base and base with first-JSON recovery. Also report plan accuracy, direction and other errors, and pair completions by model. Resample recordings for uncertainty, retaining both directions and all three seeds together. Do not select a fold, prompt or step based on these results. Rerun an affected arm only for infrastructure failure.

This tests recombination of four protocol settings on answerable examples. It does not test new EEG procedures, nor does it isolate a single causal factor behind any difference between the two fits.

## Inputs locked before inference

[Generation receipt](composition-lock.json) · [Generator](../../../projects/eeg/transfer_study/composition.py)

Use generator seed 965132 and the stock supplied-flags signal variant. The generator keeps supported contrasts at least 1 dB from zero. Each of the 16 combinations appears twice. There are eight requests in each of the four minimum expressions. The two reference placements and the supplied flags are deliberate. This test controls wording tightly. Its conclusions are restricted to this selected challenge.

```bash
python -m projects.eeg.transfer_study.composition /out/qpanel --seed 965132
```

The offline checks found no shared task IDs, input digests, lineages, seeds, normalized requests or signal fingerprints between these 32 requests and the 144 demonstration rows. Parity refers to required plans, including the demonstration goals of aborted episodes.

## With the checklist

Both complementary fits finished 48/48 recording pairs. Across the two fits this gives 96/96 correct requests on held settings and 96/96 on familiar settings. The untuned model completed 12/96 through the native tools. Reading its first valid JSON response raised that to 92/96. The difference against JSON recovery is 4.2 percentage points with a 95% recording bootstrap interval of 0 to 11.5 points. All 16 recordings tied between familiar and held settings. With this ceiling and 16 clusters we cannot establish equivalence.

These two half-data models answer a different question from the submitted full-data adapter. The strong untuned result after recovering JSON suggests that much of the observed gain concerns finishing the tool interaction reliably. [Complete counts and intervals](results/composition.json).

## Post-hoc removal of the checklist

After seeing the ceiling, repeat every arm once using the original brief prompt without the checklist. Use the same two adapters, three seeds, frozen recordings, tools, native grader and JSON recovery checks. The primary descriptive comparison is held versus familiar requests on this shorter prompt. Preserve all results. This is a diagnostic on the same items. It cannot replace the planned comparison or provide additional independent recordings.

## Results without the checklist

Without the checklist, the two adapters succeeded on 96/96 held-out requests and 96/96 familiar ones. On this shorter prompt the base scored 12/96 with first-response JSON recovery alone and 63/96 when reminders were allowed. Both adapters finished every request without reminders. The held minus familiar difference was 0.0 percentage points (95% recording bootstrap interval 0.0 to 0.0). Every observed difference was zero, so resampling these same recordings cannot reveal how often new cases might fail. The adapter selected the right plan on 96/96 held and 96/96 familiar requests, versus 80/96 for the base. A correct plan alone does not finish the task.

| Prompt | Native base | Base, first JSON without reminders | Base, JSON with fallback | Familiar | Held out |
|---|---:|---:|---:|---:|---:|
| Checklist | 12 | 92 | 92 | 96 | 96 |
| Short | 63 | 12 | 63 | 96 | 96 |

The native client can issue a reminder. The first-JSON client accepts a valid first text submission or a direct tool submission before a reminder. The fallback client preserves the rest of the native interaction if no JSON submission was recorded. With the short prompt, the native base finished 12 before reminders and another 51 afterwards. The larger native count reflects those extra turns.

Each entry counts successes out of 96 requests on the same 16 recordings. Both adapters saw the same two requests per recording in each of three passes. Each contributes one answer per recording and seed to each of the last two columns. JSON recovery re-reads an existing response, so it adds no model calls. The two training sets differ in recordings as well as configuration. This comparison is descriptive.

One local evaluation process was killed before writing results for seed 1044 on the short prompt. We reran only that seed with the same frozen inputs, model receipts and settings. The other two seeds were retained. A separate serving attempt failed at image retrieval before inference.

[Short-prompt counts and intervals](results/composition-plain.json) · [Replay both comparisons](PARITY_REPLAY.md) · [Archive hashes](parity.sha256)
