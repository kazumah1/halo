# Nearest training request

Copying the plan of the closest training request solved no complete pair on any of the three panels. This [retrieval control](../../../projects/eeg/lab/retrieval.py) tests literal example reuse. The [grammar-specific parser](BLIND.md) answers a different question about what tailored rules can do.

| Panel | Exact plans | Both plans correct | Region | Contrast order | Minimum | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic | 2/48 | 0/24 | 40/48 | 25/48 | 25/48 | 19/48 |
| Blind wording | 2/48 | 0/24 | 22/48 | 27/48 | 32/48 | 22/48 |
| LEMON | 9/48 | 0/24 | 24/48 | 28/48 | 32/48 | 48/48 |

The 144 source demonstrations split into 128 training and 16 validation examples. The index reads the pinned training Arrow file and checks each task, request and recording digest against the export manifest. Seventeen training examples ended before a plan commitment, leaving 111 candidate plans. The index uses only committed plans and has no access to validation responses.

For each query the program counts lowercase alphanumeric words and adjacent word pairs. It ranks training requests by cosine similarity of these counts and takes the earliest training row in a tie. It copies the corresponding plan with the new public event map. The [plan control](PLAN_CONTROL.md) then scores the response against the requested plan. Every response had a valid schema and matched the event map and fixed protocol by construction.

This comparison uses only language and public event codes. A limited retrieval rule can fail even when a more capable parser works well. The scores tell us nothing about EEG measurement accuracy or results on new sites.

## Reproduction

Set `STUDY` to the extracted directory containing `export`, `ready` and `cohorts`. Set `LEMON` to the prepared LEMON directory containing `pilot`. Run once on CPU from the repository root. The program returns results in argument order and a SHA-256 digest of each panel's task IDs, chosen training IDs and predictions.

```bash
python -m projects.eeg.lab.retrieval "$STUDY" \
    "$STUDY/cohorts/synthetic/pilot" "$STUDY/cohorts/blind/pilot" "$LEMON/pilot"
```

| Panel | Prediction SHA-256 |
| --- | --- |
| Synthetic | `39c083570c9d5f76a2f8ad5e34ffdf479b311f3699270bf169e0d8812c36eac7` |
| Blind wording | `6117cd1ee48870628621a2affcc9ec77862feda3512a13e4ce26b7b3c63c64e6` |
| LEMON | `07b75a62ff1e618627f9175619abb88b0ed03aa0e7c58b4433d51008c3fb4912` |
