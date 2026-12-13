# Does training still help with the same checklist?

This prospective development study follows the 24-recording [fixed-adapter test](fixed-adapter.md). In that test, 14 of 17 adapter failures ended at the tool limit. The model tried to abstain without a committed plan ID after computing a spectrum. The existing checklist distinguishes that case from an early QC failure. We test whether providing it to the adapter improves end-to-end performance.

## Design locked before generation

Use a new draw from the fixed-adapter generator with integer seed 731215. Stop on any exact match against the training exclusion index and disclose any rejected seed. Use eight recordings per relation, two requests each. Keep the seed-42 step-24 adapter, base revision, v4 evaluator, budgets and sampling settings from the fixed-adapter study. Run both models under both the ordinary prompt and the unchanged v2 checklist. Use sampling seeds 1042, 1043 and 1044 in every condition. Score all 576 episodes. No selective retries. An incomplete run cannot support the planned comparison.

The **primary contrast** is the adapter minus the base with the identical checklist and native submission requirement. Both requests on a recording must pass in the same repetition. The **practical comparison** is that same adapter against the checklist base with verbatim JSON submission before a reminder. Report both even if they disagree. Also show both models under the ordinary prompt, the effect of adding the checklist to the adapter, client recovery under each prompt, decisions reached and truncations. Client policies replay saved turns offline. No model receives answers or pair membership.

Average over repetitions within each recording, then resample whole recordings within relation for 10,000 paired bootstrap draws with seed zero. Intervals describe the 24 independent synthetic recordings. Secondary analyses are exploratory. This test changes the prompt only. It cannot show a change in weights or replace either locked evaluation.
