# EEG task science

## 1. Numerical scope

V0 accepts **250 Hz**, float64 EEG arrays in volts with named channels and a declared, as-stored reference. Non-250-Hz input is unsupported and rejected before an episode; silently resampling is forbidden. Real-recording conversion is a later, separately versioned offline step.

Use numeric arrays plus allowlisted JSON; a proposed on-disk format is `signal.npy` with shape `[channel, sample]`. The policy receives recording handles through typed tools, not arbitrary filesystem access. NumPy/SciPy are the proposed production numerical dependencies; both appear in Halo's reviewed lock, but verify their imports in the actual pinned image before relying on them. Judging installs nothing. MNE is an optional independent development cross-check, not a required evaluation dependency.

All sample intervals are **half-open** `[start, end)`. Preserve the stored reference; no filtering, rereferencing, interpolation, resampling, ICA, or SSP in these protocols. Protocol definitions live in a small public registry. Task prompts state goals; they do not enumerate FFT parameters.

## 2. Channel and segment quality

Determine one eligible ROI channel set per task, used for both conditions:

1. Resolve named ROI channels against channel metadata. An absent named channel is missing, not flat. Missing channel-name/unit/reference metadata produces independently verifiable `insufficient_metadata`.
2. Apply legitimate supplied bad-channel flags when the task requires those flags.
3. Globally exclude a channel with fewer than two finite observations as `insufficient_observations`. Otherwise exclude it as `global_flat` if its full-recording finite-sample peak-to-peak range is **below 0.5 µV**.
4. Enforce the ROI profile's minimum eligible-channel count. Never substitute another ROI silently.

For each candidate window/epoch, reject it if any eligible channel contains a nonfinite sample, has peak-to-peak range **above 150 µV** or **below 0.5 µV**, or if the candidate overlaps a supplied bad span. Equality at either threshold passes. Touching interval endpoints do not overlap. Excluded channels do not participate in segment rejection. Retain **at least 50% of candidates per condition**, plus the task's minimum count. Zero candidates means retention zero and insufficient clean data.

Match channel names exactly. Compare thresholds after converting each sample to µV. Report one segment reason in this order: incomplete (ERP only), nonfinite, high amplitude, local flatness, supplied bad span. The flag choice gates both supplied channel and span flags. Channel exclusion order is missing, supplied bad, insufficient finite observations, then global flatness.

Require one observed code per requested label. Missing names, channel types, reference, or a usable mapping produces `insufficient_metadata`. The input schema requires volts and 250 Hz. Compute both conditions' QC counts before reporting insufficient data, and apply the power floor only after both conditions pass retention. Use the unrounded reference contrast for the direction verdict.

Public `bad_channels` and `bad_spans` contain only legitimate supplied acquisition/QC flags for tasks that ask agents to apply them. **Never export the generator's injected-defect labels as those flags when testing defect identification.** Global flatness must be discovered from samples. V0 does not claim clipping detection: an ADC-rail task requires a separately frozen rail definition, metadata validity rules, and boundary tests. Peak-to-peak rejection alone does not certify absence of clipping.

These thresholds are controlled benchmark conventions. MNE explicitly notes that suitable rejection thresholds depend on the dataset and hardware [3].

## 3. Protocol `alpha_welch_v0`

| Item | Exact definition |
| --- | --- |
| Default ROI | `posterior4`: O1, O2, P3, P4; minimum 3 eligible. |
| Alternative profile | `occipital2`: O1, O2; minimum 2 eligible. |
| Candidates | Within each condition span, consecutive 500-sample windows anchored to its start. Discard incomplete tails; never join across gaps. |
| Default minimum | 10 accepted windows per condition: 20 clean seconds. A validated variant requires 20 windows: 40 seconds. |
| Estimator | Demean each channel/window; periodic Hamming; 500-point real FFT; one-sided PSD; no zero padding or overlap. |
| Alpha bins | 8 ≤ frequency < 13 Hz: bins 16–25, spaced 0.5 Hz. |
| Integration | Sum those PSD bins × 0.5 Hz, then × 10^12 to obtain µV². |
| Aggregation | Arithmetic mean across eligible channels and accepted windows, separately per condition. |
| Contrast | For ordered conditions `[A, B]`, `10 log10(power_A / power_B)` in dB. Default order: eyes closed, then eyes open. |
| Floor | `unresolvable_band_power` if either power is below 10^-6 µV². |
| Direction | `first_higher` above +0.1 dB; `second_higher` below −0.1 dB; otherwise `within_resolution`. |

For N = 500, define `w[n] = 0.54 − 0.46 cos(2πn/N)` and `X = rFFT(w × (x − mean(x)))`. PSD is `abs(X)^2 / (250 × sum(w^2))`; double positive-frequency bins except Nyquist. DC and Nyquist remain undoubled. Average **powers before taking the log ratio**. MNE documents the corresponding explicit Welch options [1].

## 4. Protocol `erp_mean_v0`

| Item | Exact definition |
| --- | --- |
| Default ROI | `centroparietal3`: CPz, Pz, POz; minimum 2 eligible. |
| Alternative profile | `parietal1`: Pz; minimum 1 eligible. |
| Epoch | Event sample `s`: `[s−50, s+200)`, i.e. −200 to 800 ms exclusive. |
| Boundaries | Reject incomplete epochs; include them in candidate counts. Generated valid events are at least 250 samples apart. |
| QC | Evaluate the entire epoch before baseline correction. |
| Baseline | Subtract each epoch/channel's mean over `[s−50, s)`: exactly 50 prestimulus samples. |
| Measurement | Mean over `[s+75, s+125)`: 300–500 ms, excluding 500 ms. |
| Default minimum | 20 accepted epochs per condition. A validated variant requires 30. |
| Aggregation | Equal weights over measurement samples, eligible channels, and accepted trials within each condition; convert volts to µV. |
| Contrast | Ordered conditions `[A, B]`: `mean_A − mean_B`, in µV. Default order: condition A, then condition B. |
| Direction | `first_higher` above +0.1 µV; `second_higher` below −0.1 µV; otherwise `within_resolution`. |

MNE baseline intervals include both endpoints: `baseline=(-0.2, 0)` would include the stimulus sample and does **not** implement this contract [2]. Use integer indices or the exact final prestimulus timestamp. This is a mean-amplitude measurement, not an automatically identified ERP component.

## 5. Shared contract types

Schemas reject unknown fields, nonfinite numeric outputs, and invalid enum values. Optional missing metadata is represented explicitly for intentional insufficiency cases, rather than by corrupt files.

| Type | Fields / purpose |
| --- | --- |
| `PublicCase` | `schema_version`, opaque `task_id`, `family`, natural-language `goal`, recording handle, input digest, registry version; public recording metadata: shape, sampling rate, units, channel names/types, reference, supplied flags, condition-code mapping, spans/events with integer samples. No verifier or generator state. |
| `AnalysisPlan` | `protocol_id`, version/hash, `roi_profile`, ordered semantic `contrast`, observed `condition_map`, `minimum_count`, required flag handling. Only finite registry-supported combinations are valid. |
| `Submission` | Task/plan identity, status `ok` or `abstain`, ordered `condition_labels`, label-keyed `condition_values`, `condition_unit`, `contrast_value`, `contrast_unit`, direction, nullable abstention reason, evidence/receipt IDs. |
| `Evidence` | Input/plan hashes; eligible/excluded channels and reasons; candidate/accepted IDs; rejected IDs/reasons; condition counts/fractions; discarded tails; actual execution receipt. Window IDs encode sample bounds; epoch IDs identify input events. |
| `Grade` | Boolean `success`, binary `reward`, reason code, diagnostic fields for authorized development. Blind-test diagnostics do not reveal answers. |
| `VerifierSpec` | Trusted requested ROI profile, contrast order, condition semantics/mapping, required constraints, input digest and protocol version. It defines the requested plan, **not a latent numeric answer**. |
| `CaseSpec` | Private generation seed, signal/nuisance parameters, lineage/split assignment, requested task variant. |
| `CaseBundle` | `public_dir`, trusted `verifier_ref`, private provenance reference, version/digests. The policy sees only its projected `PublicCase`. |

Illustrative public request and corresponding plan, containing no measurement answer:

```json
{
  "task_id": "opaque-example",
  "family": "alpha_compare",
  "goal": "Using occipital sensors, compare eyes-open relative to eyes-closed alpha power. Require 40 clean seconds per condition.",
  "recording_handle": "recording-1",
  "registry_version": "eeg_v0"
}
```

```json
{
  "protocol_id": "alpha_welch_v0",
  "roi_profile": "occipital2",
  "contrast": ["eyes_open", "eyes_closed"],
  "condition_map": {"C1": "eyes_open", "C2": "eyes_closed"},
  "minimum_count": 20,
  "apply_supplied_flags": true
}
```

The mapping above must come from observed metadata. Missing/ambiguous mapping yields `insufficient_metadata`; never infer eyes-open/closed from expected alpha strength. `VerifierSpec` never supplies missing public observations to the policy or substitutes them into an otherwise unsupported analysis. Missing actual observations despite a valid mapping instead produces insufficient clean data.

For successful submissions, condition labels exactly match the committed order. Alpha condition values use `uV2` and the contrast uses `dB`; ERP uses `uV` for both. The first/second labels determine the ratio/subtraction, including reversed-order variants. Abstentions have null numerical result fields.

Proposed interfaces, reconciled with the implementation plan:

```text
generate_case(spec: CaseSpec, output_root: Path) -> CaseBundle
export_public_case(bundle: CaseBundle, destination: Path) -> PublicCase
load_public_case(root: Path, task_id: str) -> PublicCase
reference_alpha(case: PublicCase, plan: AnalysisPlan) -> dict[str, object]
reference_erp(case: PublicCase, plan: AnalysisPlan) -> dict[str, object]
grade_submission(case: PublicCase, verifier: VerifierSpec,
                 submission: Submission | None,
                 evidence: Evidence | None) -> Grade
```

Typed policy steps are `inspect_recording`, `summarize_qc`, `commit_plan`, `compute_spectrum`/`compute_erp`, then `submit_result`; requests carry explicit recording/plan/QC handles. **Commit the plan before exposing comparative measurement outcomes.** The commit fixes ROI, mapping, ordered contrast, minimum counts, and protocol for the episode; later measurements cannot trigger plan changes. Precommit validation checks public compatibility, not hidden answers. Legitimate metadata/QC abstentions may submit their observed evidence without computing a contrast.

Tools validate handle provenance and record parameters. Spectral/ERP tools expose the requested measurements, not a complete answer to the natural-language goal. Quality summaries expose signal-quality observations without a comparative effect. `submit_result` verifies the final structured response.

The initial pilot budget is **8 tool calls, 10 assistant turns, and 4,096 generated tokens in total per episode**, counting failed tool calls and retries. Enforce these through supported Halo controls plus explicit harness accounting where needed; these are not invented YAML field names. Log observed use and every truncation. Any budget revision is made before a comparison and applied to every compared model. Keep tool outputs compact summaries and opaque handles, never raw signal arrays in the prompt.

## 6. Grading and legitimate abstention

The production grader reopens the immutable supplied signal, recomputes selection/QC/statistics, and checks the plan against `VerifierSpec`. A valid unrelated ROI or an unrequested reversed contrast fails. No grader LLM interprets the goal. Never accept the min/max envelope of multiple pipelines.

Reward is 1 only for a complete valid result or a correct abstention; otherwise 0. Require exact plan identity, channel/segment selections, counts, reason codes, and direction. Proposed numeric tolerances:

- Power: absolute error ≤ `1e-4 µV² + 1e-4 × abs(reference)`.
- dB contrast: absolute error ≤ 0.001 dB.
- ERP means/contrast: absolute error ≤ 0.001 µV.

Use unrounded values for direction. Verify condition values and contrast jointly. The harness creates execution receipts; model-authored evidence is untrusted.

Allowed abstentions are `insufficient_metadata`, `insufficient_roi_channels`, `insufficient_clean_windows`, `insufficient_clean_trials`, and `unresolvable_band_power`. Evaluate prerequisites in that order: unresolved metadata first, then channels, then counts/retention, then power. Record failed conditions explicitly. Tool errors, budget exhaustion, or model uncertainty are not rewarded abstentions. Unsupported formats/rates are dataset validation failures, not positive abstention examples.

Codex's production grader and Claude's reference must use independent numerical/QC code paths. Shared schemas and metadata parsing are allowed; shared spectral, baseline, rejection, or aggregation helpers cannot establish independence. Simulator intent is never the measured target.

## 7. Isolation and splits

Separate read-only episode input, writable outputs, generation provenance, and grader state into non-overlapping roots/processes. Private roots are absent from policy mounts/import paths; typed tools also enforce handle/path isolation. Reject cross-boundary links and traversal. Public inputs contain no seeds, answers, latent effects, hidden-task manifests, or instance-specific generator state; `info['bads']`, if constructed, contains channel names only.

Generator source may ultimately be public under submission rules. Security must not depend on secret algorithms: isolate **instance-specific hidden state and grader answers**. Audit filenames, metadata, stdout, caches, and tool errors for leakage.

Assign splits before generating variants or teacher trajectories. Proposed proportions: 70% train, 15% development, 15% blind test. Group real data by participant across sessions/families; synthetic data by participant/base-recording lineage, including descendants, swaps, crops, and perturbations. Never split related windows/trials independently. Balance measured directions; keep legitimate insufficiency a minority, initially 20%. Report answerable accuracy, false abstention, legitimate abstention accuracy, and per-family/variant results.

## 8. Headroom before training

One fixed protocol/profile per family is a **numerical bootstrap**, not a ready training benchmark. Validate the finite ROI profiles, both contrast orders, varied public condition/event-code mappings, and both minimum-count requirements before training. Each goal has one frozen permitted combination in `VerifierSpec`; variants are not permission to choose an easier analysis. Include reversed/within-resolution measured effects and cases requiring channel exclusions or legitimate abstention.

For v0, changed requirements are paired requests about the same recording in **separate episodes**, each with its own task ID, plan, and evidence. Keep all pairs in the same lineage split. This tests whether the workflow follows the current request and avoids stale results without adding mutable mid-episode requirements to the first environment.

Compare the strongly prompted base model with a simple template/rule controller under the same tools and budget. Inspect real error categories. Proceed only if useful goal interpretation, selection, QC, or reporting decisions show measurable headroom. If either approach nearly solves the suite, revise the validated task distribution or stop the training claim. Do not assume a small model is weak or manufacture ambiguity to lower its score.

## 9. Required verification

- Analytical fixtures: coherent 10 Hz, 10 µV peak sinusoid gives 50 µV² integrated power; doubling amplitude gives fourfold power and approximately 6.020599913 dB. ERP baseline-offset/known-window-shift fixtures have exact corrected means.
- Boundary fixtures: controlled PSD/bin-selection arrays verify 8 Hz inclusion/13 Hz exclusion. Do not assume a 13 Hz sinusoid contributes zero in-band power after Hamming leakage. Check baseline/response endpoints, annotation overlap, count minima, threshold equality, missing mapping, missing/all-nonfinite/flat channels, and non-250-Hz rejection.
- Metamorphic fixtures: channel permutation and condition swap preserve/reverse the appropriate results. Offset invariance follows the defined correction. Scaling gives quadratic power/linear amplitude **only while QC classifications remain unchanged**; otherwise recompute expected eligibility and results.
- Adversarial mutations: wrong units/sign/ROI/mapping/protocol, fabricated evidence, omitted QC, false abstention, postmeasurement plan changes, hidden-state access, and answer-correlated metadata must fail.
- Recompute from saved bytes and compare independent implementations tightly; never use a test that merely calls the production helper twice.

## 10. First 24-hour decision

Start after official setup and the common contract. First validate spectral analytical/boundary cases, then **100 varied CPU spectral cases**. Require numerical agreement, zero adversarial false accepts, isolation checks, official-image replay, and one real Halo rollout before producing demonstrations.

Then run approximately **40–80 matched-budget spectral LLM pilot episodes**, with a frozen task list and template baseline. Record completion, valid measurements, false refusals, failure categories, latency, and available headroom; this is a diagnostic pilot, not a precise improvement estimate. Pass the scientific/headroom gates before adding ERP or scaling data.

SFT requires replayable verified trajectories. RL additionally requires a trustworthy stable reward, sufficient successful tool use, and an authorized experiment budget. Preserve SFT as a comparison and possible final result. Any unexplained numerical disagreement, private-state leak, unavailable runtime dependency, or absent policy headroom is a no-go for scaling.

## Five recurring traps

1. Simulator truth substituted for measurements of saved noisy signals.
2. Pipeline mismatches hidden by loose tolerance or multiple-method envelopes.
3. Injected defect labels or episode secrets leaked through public metadata.
4. Unsupported refusals rewarded as scientific caution.
5. Resolution labels interpreted as statistical significance, biological equivalence, or clinical conclusions.

## Primary sources

These sources support implementation semantics; proposed numerical choices above remain project decisions.

1. [MNE Welch PSD parameters](https://mne.tools/stable/generated/mne.time_frequency.psd_array_welch.html).
2. [MNE Epochs: baseline endpoints and rejection](https://mne.tools/stable/generated/mne.Epochs.html).
3. [MNE bad-span rejection and dataset-dependent thresholds](https://mne.tools/stable/auto_tutorials/preprocessing/20_rejecting_bad_data.html).
4. [MNE bad-channel handling](https://mne.tools/stable/auto_tutorials/preprocessing/15_handling_bad_channels.html).
5. [MNE reference semantics](https://mne.tools/stable/auto_tutorials/preprocessing/55_setting_eeg_reference.html).
