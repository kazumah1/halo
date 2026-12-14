# External recording test on MPI-LEMON

This follow-up asks whether the fixed model can execute the same alpha protocol with a different laboratory's recordings, acquisition codes and request wording. The model sees tool responses and metadata. Raw samples stay with the local signal processor. The dataset is public and pretraining exposure is unknown.

## Comparison fixed before model inference

Use the [same three checkpoints and decoding seeds](PROTOCOL.md) with checklist v2 only. Score both directions on each participant in one seed as a pair. A numerical result requires the correct plan, values, units, labels, direction and submission through the v4 verifier. Compare the step-64 adapter with the original adapter through native tools and with base using direct submissions or verbatim JSON from the first text turn before a reminder. Also report native base, correct plans and every failed pair. Average within participant before resampling the 24 participants 10,000 times. Use the exploratory 95% percentile interval without a multiplicity adjustment. Repeat an entire affected arm and seed for infrastructure failure only. The new panel cannot select a checkpoint or change the original evaluations.

Take the first 24 directories in lexical order in the [GWDG raw EEG directory](https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/EEG_MPILMBB_LEMON/EEG_Raw_BIDS_ID/). The [source reader](../../../projects/eeg/transfer_study/lemon_source.py) pins this list and a SHA-256 over the ordered file checksums. No participant was selected or replaced based on signal quality, contrast or model behavior. This convenience sample is order-confounded. All 24 recordings start with eyes closed.

The [request generator](../../../projects/eeg/transfer_study/lemon.py) crosses six new phrasings with two channel groups and two clean-window minimums. Three phrasings use seconds and three use two-second windows. Each person receives two opposite questions on the same signal. The 48 texts are distinct. No text exactly repeats a prompt from the five preceding transfer panels. The [isolation check](../../../projects/eeg/transfer_study/isolation.py) found zero indexed matches on normalized goals, input hashes, signal fingerprints, lineage IDs or task IDs. Maximum word-set Jaccard against the candidate demonstration export was 0.39535. This tests a new source and phrasing together. It reuses the analysis family, plan options and tools.

## Signal checks recorded before inference

Use the first 60 seconds of each state from the first two blocks. S200 marks eyes open and S210 marks eyes closed. Each block starts at the first of 30 consecutive triggers, two seconds apart. Convert the one-based markers to sample offsets. Keep O1, O2, P3 and P4 at their stored reference. One header, sub-010020, retained the filename Untitled. Bind data and markers by the archive directory and file hashes. MNE 1.13.2, given the corrected filenames in a temporary header, agreed on all 48 onsets and 28.8 million extracted values.

Filter each state separately at 2500 Hz with a fourth-order Butterworth 1–40 Hz bandpass applied forward and backward. Downsample tenfold with a polyphase filter. [SciPy Welch estimates](../../../projects/eeg/transfer_study/lemon_power.py) at 250 Hz agreed with the independent direct Fourier reference within 1e-9 dB. Against the native-rate analysis, clean window counts and eligibility never changed. The largest absolute shift was below 0.000825 dB. Each state must have at least 15 of 30 clean windows even when the request specifies only ten.

All 24 participants qualified for numerical output. All had higher closed-eye alpha under the assigned analysis. A rule assuming a uniform physiological direction could therefore predict the sign from the request alone. The test adds no evidence about abstention, atypical physiology, clinical validity or an ability to interpret raw waveforms. It requires numerical agreement with the reference within the verifier tolerances. The separate per-electrode table export uses independent window masks at each site and reports mean band power in dB relative to 1 µV². It is excluded from the v4 cohort.

## Rebuild the inputs

Use the pinned [Halo image](REPRODUCE.md) with the checkout mounted at /work, a fresh local scratch folder mounted at /data, and the checkout as the working directory. The download requests about 1 GB of headers, markers and binary prefixes. Omit `--download` to use an existing verified cache.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m projects.eeg.transfer_study.lemon \
    --cache /data --output /data/lemon --download
```

The [evaluation rows](../../../projects/eeg/halo/freeze.py) have SHA-256 `272f5e5366bfcd64feff22aa92160c0748f5433cefbc9cfdbc685cd8ca107412`. The freeze at that mount path has SHA-256 `5090b7c85c941fb47b33fddb4df721e8f0c6a10ce2a3b7536b0280da0290f07b`. Exact floating-point bytes can vary outside the image. The manifest records the parent evaluator commit and separate hashes of the conversion scripts. Use panel `lemon` for [measurement](../../../projects/eeg/transfer_study/measure.py) and [reporting](../../../projects/eeg/transfer_study/report.py).

[Babayan et al., Scientific Data 6, 180308 (2019)](https://doi.org/10.1038/sdata.2018.308) describe the recording protocol. [MPI-LEMON](https://doi.org/10.15387/fcp_indi.mpi_lemon) lists the [Open Data Commons Public Domain Dedication and License](https://opendatacommons.org/licenses/pddl/1-0/) on its [INDI data page](https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON.html).

## Results

The submitted adapter completed both requests in all 72 participant-seed trials. The earlier adapter completed 71. Both correct plans were committed on 72 and 71 trials respectively. Native base completed 12 trials, growing to 46 with first-response JSON recovery. All arms received checklist v2. Against recovered base, the submitted model gained on nine people, lost on none and tied on 15. The paired difference was 36.1 percentage points (95% participant bootstrap interval 16.7 to 55.6). Against the earlier adapter the gain was one trial on one person (1.4 points, interval 0.0 to 4.2). This supports transfer of the trained workflow to recordings from another lab. The two adapters were essentially tied here.

The [complete counts](results/lemon.json) come from regrading the nine archived arms inside the pinned Halo image. This verifies scoring separately from the H200 model calls. It does not measure full Docker-host replay time.
