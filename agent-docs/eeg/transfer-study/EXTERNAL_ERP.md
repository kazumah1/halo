# Transfer to active visual oddball recordings

Can the model apply a requested protocol to measurements from an independent recording study? For each person we ask for the Pz result, then the equal average of Cz and Pz. Both requests use the same shuffled table. The model sees counts and amplitudes, with no participant metadata or raw samples. The task measures protocol selection, checking the evidence and calculating a contrast. It does not measure EEG preprocessing skill or diagnose anyone.

## Source and scope

Isbell, Peters, Richardson and De León, [OpenNeuro ds006018 v1.2.2](https://doi.org/10.18112/openneuro.ds006018.v1.2.2), [CC0 declaration](https://github.com/OpenNeuroDatasets/ds006018/blob/18bda79e8df19a4ccd5020111914a12158272469/dataset_description.json). The [study](https://doi.org/10.1038/s41597-025-05209-z) adapted the ERP CORE visual oddball task at UC Merced. These are separate recordings from both PhysioNet EEGMMIDB and the original ERP CORE sample. The source was publicly available before this evaluation, so we cannot rule out pretraining exposure. The task templates and thresholds are ours.

We took all 24 recordings from sub-001 through sub-024 in numeric order. No screening by EEG result or model performance. The paired prompts share one wording pattern. Across people, the two subtraction directions, three minimum counts (20, 30, 34) and four symmetric margins (0.5, 2, 4, 6 µV) occur in all 24 combinations once. Those are deliberately varied analyst requirements, with no clinical interpretation. A measurement needs the minimum at each requested site in each condition. Each prompt uses the displayed one-decimal values.

The resulting reference answers include 16 pairs with insufficient evidence and eight with enough trials. All eight numerical contrasts change when the requested sites change. The category remains the same within every pair, with four higher, four lower and no within-margin pairs. A policy that always declines can guess the decision on 32 of 48 prompts. Report valid calculations separately from supported abstentions. Count independent people, rather than treating requests or decoding seeds as additional people.

## Reconstruct the table

1. Decode the 31-channel BrainVision multiplexed little-endian float32 stream at 500 Hz and scale by 0.0488281 µV per unit. Cz was the acquisition reference. With R equal to the average of LM and RM, the reconstructed signals are −R, Pz−R and Fz−R. Use VER−Fp2 as a vertical eye-movement proxy. Filter continuously with a second-order Butterworth bandpass design, 0.1 to 30 Hz, forward and backward.
2. Exclude the 10 preliminary stimuli. Verify the final 200 contain eight of each of the 25 [letter codes](https://github.com/OpenNeuroDatasets/ds006018/blob/18bda79e8df19a4ccd5020111914a12158272469/sub-001/eeg/sub-001_task-visualoddball_events.json). Matching digits indicate a target, all other stimulus codes a standard. Add the authors' 20 ms monitor correction to each zero-based TSV stimulus sample. Keep only stimuli immediately followed by a correct response (201) from 200 through 1,000 ms after corrected onset.
3. Use complete epochs from −200 through 798 ms. Reject an epoch everywhere for ocular peak-to-peak amplitude over 100 µV. Reject separately at each site for peak-to-peak amplitude outside 0.5 to 100 µV. This screen cannot eliminate all artifacts. Site means can use different trial sets.
4. Subtract each epoch's mean over the 100 samples immediately preceding corrected onset. Average accepted epochs and report mean µV from 300 through 598 ms. Include the 100 through 198 ms window and Fz as alternatives. This measures a late voltage difference, without isolating a unique neural generator.

## Rebuild from public files

Run this Bash snippet from the repository root. Keep the temporary directory private. It downloads only task files, with no demographics. The extractor checks one combined SHA-256 over 144 file digests before interpreting the channel indices. A different snapshot fails closed.

```bash
set -eu
umask 077
root=$(mktemp -d)
base=https://s3.amazonaws.com/openneuro.org/ds006018
for i in {1..24}; do
    s=$(printf 'sub-%03d' "$i")
    mkdir -p "$root/$s/eeg"
    for suffix in eeg.eeg eeg.vhdr eeg.vmrk eeg.json events.tsv events.json; do
        file="$s/eeg/${s}_task-visualoddball_$suffix"
        curl -fsSL --retry 3 "$base/$file" -o "$root/$file"
    done
done
python -m projects.eeg.lab.external_erp --root "$root" --output "$root/visual.jsonl"
```

The 48-line file has SHA-256 `925d3ec2fbc417eb6ee5513739733b39d0f0d6dbbbbca7dbc94d6173a2c7e7b5`. The pinned Halo image and Python 3.12.11 with NumPy 2.5.5 and SciPy 1.18.1 produced identical bytes.

For an optional cross-check in an environment with MNE 1.13.2, run `python -m projects.eeg.lab.external_erp_check --root "$root" --cases "$root/visual.jsonl"`. MNE reads the BrainVision headers and marker files independently, reconstructs the reference and runs its own epoch rejection, baseline and averaging. It shares SciPy's filter design and implementation. All 288 unique row counts and rounded amplitudes matched. MNE may warn about missing electrode coordinates or channel unit labels when setting types. No locations enter the calculation.
