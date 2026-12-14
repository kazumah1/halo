# Paired EEG query requests

`projects.eeg.lab.program_holdout.cases(seed=312729)` yields 96 synthetic requests in 48 adjacent pairs. Give the model only the `question` field alongside the common task instructions. Keep the remaining fields with the evaluator. They identify the pair, define the database vocabulary and specify the expected calculation. The generator reads no files and supplies neither SQL nor subject data.

Each domain contributes 12 pairs. The domains cover event-related potentials, motor band power, sleep spectra and steady-state responses. Every pair shares a code key, a margin and a study context. Three pairs per domain reverse the contrast, three replace one electrode, three change the measure and three change the minimum count per cell. Use the same hidden subject data for both members of a pair to isolate the effect of that edit.

The four contrast phrasings each put the first listed condition on the positive side 12 times and on the negative side 12 times. Requests for one, two and three electrodes each occur 32 times. Changing the seed changes the mappings, pair order and thresholds. It reuses the same study descriptions and wording, so a new seed alone does not establish transfer to new language.

Run `python -m pytest -q tests/cpu/eeg/test_program_holdout.py` to check reproducibility, the paired changes and agreement between the prose and scoring metadata. These checks cover request construction. They do not assess model accuracy or establish separation from a training corpus.
