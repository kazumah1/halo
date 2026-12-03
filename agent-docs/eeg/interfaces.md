# EEG development interfaces

The numerical and evaluation design is in [science.md](science.md).
Shared records and the registry live in `projects/eeg/contracts/`.
Each public case is `ROOT/TASK_ID/case.json` plus `signal.npy`. Task variants
have one public record each. The signal digest hashes the NPY bytes.
Mount only the public input under ROOT. Verifier and generation records are
trusted only and must live elsewhere.

Use `load_public_case(root, task_id)` for validated metadata and
`load_signal(root, case)` for a read-only array. Plans record two distinct
ordered condition labels. The execution layer checks admissibility and
binds an opaque plan ID to the registry version and serialized plan.
At submission, evidence comes from the environment's receipt ledger.
An abstention without a computable plan may have a null plan ID.

## Tool payloads

All parameters are required except where the nested record permits null.
Responses use a success payload or an error object with a short code.
Each attempt consumes budget. Handles are valid within their issuing episode.

| Tool | Arguments | Success |
| --- | --- | --- |
| inspect_recording | recording_handle | PublicCase |
| summarize_qc | recording_handle, roi_profile, apply_supplied_flags | qc_id, eligible_channels, excluded_channels |
| commit_plan | recording_handle, qc_id, plan (AnalysisPlan) | plan_id |
| compute_spectrum | plan_id | receipt_id, condition_values, condition_unit, accepted_counts, candidate_counts, abstention_reason |
| compute_erp | plan_id | Same fields as compute_spectrum |
| submit_result | submission (Submission) | recorded (boolean) |

A QC-based abstention can use the QC receipt in receipt_id when the missing
prerequisite prevents plan commitment. Report submission recording without
revealing verifier outcomes. Only scoring returns the binary objective.

## Generator bundle

Use `projects/eeg/fixtures/` for small fixture builders and curated fixture
definitions. Generate recording bytes into an output directory outside Git.
Generator tests live in `tests/cpu/eeg/test_generation.py` and
`tests/cpu/eeg/test_splits.py`.

Within the bundle output directory, put public cases in
`public/TASK_ID/{case.json,signal.npy}`, verifier specs in
`trusted/verifier/TASK_ID.json`, and generation records in
`private/provenance/TASK_ID.json`. The generator writes each verifier
spec using the requested plan and digest of the saved recording. Numeric
measurement targets do not belong in these specs. Export or mount only
`public/` for a rollout. Keep provenance and trusted artifacts outside Git.

Supply the opaque task ID separately from the seed. Persist the seed-to-ID
assignment privately and reuse the supplied ID on replay. Use unique random
IDs across distinct tasks, including paired requests sharing a signal.

Use Claude's independent reference in an offline dataset audit to measure
direction balance from saved bytes. Keep the generator independent of both
reference and grader imports. Lock splits by lineage before generation and
freeze the selection rules before the blind run. The participant-designated
sealed evaluation owner runs the shared generator for blind cases and controls
access to those bytes and manifests. Claude can verify digests and review
reports without opening the sealed data. Train and development exports exclude
the sealed cases.
