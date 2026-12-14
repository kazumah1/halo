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
