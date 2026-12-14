# Replication protocol

We kept the submitted seed 42 weights fixed. For two additional runs we changed the Halo seed and data seed together to 43 or 44, using the same preflight data and 64 updates. Run all 24 original synthetic pairs with the checklist and the same three inference seeds per adapter. Report every result. Reference base and original runs come from the earlier matched study and are not contemporaneous. No checkpoint selection or pooling of inference seeds as independent people. A separate forced-choice diagnostic uses the same pinned 100 general knowledge items in two answer orders as before.

The earlier strict instruction and arithmetic tasks showed floor effects. A new exploratory screen uses 32 new code-ordering items and 32 arithmetic items with an explicit final line, seed 1042 and greedy generation. The entire final line must match and the generation must finish normally. This tests the fixed adapter against the base. Keep all misses and do not combine it with the first screen.

## Format check

The [new screen](format-check.json) gave the base 32/32 and the new adapter 31/32 on instruction following. The adapter called the penultimate code the last one on one request. Both got 32/32 on arithmetic. The earlier strict integer-only format remains a failure. The two screens use different prompts, token budgets and tasks. These results cannot establish non-inferiority.

Run `python -m projects.eeg.transfer_study.format_check http://127.0.0.1:8000/v1 format-check.json` against the study server. The two models alternate first position by item within each type. No tool calls are executed.

## Results by training seed

The three middle columns use the same sampling seeds on the same recordings. The last column counts general knowledge items answered correctly under both option orders. Base scored 59/100 on that diagnostic. Trainer times exclude setup and inference.

| Training seed | Trainer | 1042 | 1043 | 1044 | Both requests | Both plans | Both orders |
|---|---:|---:|---:|---:|---:|---:|---:|
| [42](results/synthetic.json) | 102.3 s | 23/24 | 23/24 | 23/24 | 69/72 | 69/72 | [63/100](forced-choice.json) |
| [43](results/replica43.json) | 99.17 s | 21/24 | 21/24 | 20/24 | 62/72 | 62/72 | [63/100](forced-43.json) |
| [44](results/replica44.json) | 83.4 s | 24/24 | 24/24 | 24/24 | 72/72 | 72/72 | [64/100](forced-44.json) |

The 62–72 range matters. Seed 43 passed every threshold pair but missed five equivalent and five reversed pairs. Its advantage over the base with JSON recovery was +12.5 percentage points (95% recording bootstrap interval −5.6 to +30.6). For seed 44 the difference was +26.4 points (+11.1 to +41.7). These are separate estimates conditional on each checkpoint. Picking the highest scoring seed after seeing these numbers would bias the comparison.

Base completed 7/72 through tools and 53/72 with first-response JSON recovery. The earlier adapter completed 59/72. Each new run saw the same 133,094 supervised tokens. The fixed seed-42 adapter remains the only model evaluated on the additional panels among these three training seeds. These repetitions test training variability on 24 recordings. They add no independent recordings. With three runs, we cannot reliably estimate the chance of a weaker future training run.

The [audit procedure](JUDGE.md) checks both training receipts, seed settings and archived predictions. The replicas are separate from the [new wording test](BLIND.md) and the earlier sealed experiment.
