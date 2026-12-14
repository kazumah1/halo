# One adapter for the paired EEG tasks

## Decision before evaluating

Seed 42 is the sole primary model. Seed 73 is a replication with independent initialization and shuffle, never a replacement. We train from the pinned Ministral 3B base with Halo. Each run produces one rank-64 LoRA adapter. Inference uses one set of weights throughout with no model selection, new tools, repairs or routing.

[The training generator](../../../projects/eeg/lab/unified_fit.py) combines the previous 1,024 balanced and 1,024 mixed examples with 896 new analysis requests and 128 additional everyday tasks. The new quartets vary sign, list order, study background, signed voltage instructions and label length. Some omit lists. We give priority to the requested subtraction direction in the shared instructions. The total is 2,816 analysis examples and 256 other examples. Validation uses the same 64 held-back prompts as before. No peak percentage power change or peak interval target appears. We keep duplicate practice examples. We use 768 updates, one epoch, a learning rate of 0.00007 and the same frozen base. The [training fingerprints](../../../projects/eeg/lab/unified_lock.json) bind both seeds.

All previous tests are development diagnostics. We designed this recipe after observing those errors, including study labels and subtraction language. Compare the same original, imagery, visual, auditory and general checks, the initial study, fixed-name, language, context and joint tests. Use the original seeds and count every failure. Test generalization on a new panel from a separate writer who has task specifications but no repository or previous examples. Compare both seeds and all four earlier fits. Freeze the panel before generating any answers to it. No fit selection after results.

The audit uses eighths for synthetic signal values throughout, matching the earlier paired study. On a generated audit table with decimal tenths, a mathematically tied peak was positive by a floating-point residual. The positive fraction was 1 instead of 2/3. This remains a limitation for nearly equal floating-point measurements in practice.

## New comparison fixed before generating answers

The independent AI writer received a parameter schedule, the schema conventions and the requirement to reverse subtraction while keeping mention order fixed. [The final questions](../../../projects/eeg/lab/unified_voice.json) have 96 new names and 16 pairs of subtraction wordings with three scenarios per pair. Wording patterns can overlap earlier examples. The new panel tests new combinations in a shared schema. It cannot establish performance on arbitrary SQL or on new biological findings.

For each of 48 scenarios we cross both directions with both list orders and no list, for a per-person contrast and one paired group statistic. Each model has 1,728 requests across the same three decoding seeds, 1042 through 1044. Every query must return the specified values on four synthetic tables including zero and one complete pair. The primary endpoint requires all twelve queries to pass at one decoding seed. Secondary endpoints include the eight listed queries only, the four without an inventory, breakdowns by statistic and the effect of a list swap. Failure to finish counts as a miss.

The primary contrast is the fixed seed-42 unified fit versus balanced, which led the preceding joint test. Use the paired percentile bootstrap over the 16 wording pairs with all their scenarios and sampling seeds together. The 144 blocks are dependent. Report the second fit, no-list, language and mixed comparisons descriptively. Include the repeated recording and general checks even where the new model loses. [Input fingerprints](../../../projects/eeg/lab/unified_panel_lock.json) · [Evaluation](../../../projects/eeg/lab/unified_panel.py)

## Overlap check before seeing any new model results

The [audit](unified-overlap.json) removes the shared instructions and inventory, then masks the two condition names by order of mention. The 3,072 training rows have 2,990 distinct full prompts and 1,386 distinct EEG analyst questions without lists. None of the 192 fresh analyst questions matches a training or validation question. The largest three-word Jaccard similarity to any masked training question was 0.162. Shared sentence patterns, definitions and the same schema remain.

One of 192 requests repeats a parameter combination when we ignore the names. The reverse per-person request of scenario 39 (index 38) has the same direction relative to mention order, mean voltage, PO8, limit 76 and minimum four as training row 1868. Keep it in the primary analysis and report the all-twelve score without that entire scenario as a sensitivity check. Validation has no repeated plan.

Using the true name spans, independent bag-of-words classifiers correctly identified all four of metric, summary, report and direction on 41/192 questions. A nearest training question by masked trigram similarity gave the right direction on 128/192. Neither control executes queries. These checks measure how much can be inferred from vocabulary. They do not rule out memorization or template learning. [Audit code](../../../projects/eeg/lab/unified_overlap.py)

## Additional descriptive comparisons

After seeing the repeated recording checks and before grading the new panel we added [two untuned controls](../../../projects/eeg/lab/unified_controls.py). Both see the same final requests, use the same base weights, batch size and sampling settings and get the same output budget. The five-shot version receives the first training conversation of each report type in their original order, positions 0, 4, 12, 20 and 28. This gives an example of every output type in every request without choosing one for a particular question. It costs extra input tokens. The original six-way comparison and its primary endpoint stay fixed.

The [retention check](../../../projects/eeg/lab/unified_retention.py) uses exactly matched scenario and decoding seed. We ask how often the new fit solves a whole twelve-query block solved by at least one specialist and how often it solves a block all four missed. Their union is an oracle that gets to see outcomes, so it cannot be used for prediction.

## Wording follow-up after reviewing the primary scores

The original schedule assigned each wording pair a fixed metric, summary, electrode and group statistic. Errors on a wording might reflect those assignments. To examine this, take scenarios 1–16 in order, keep everything except the subtraction clause and cross each scenario with all 16 pairs of phrases. This gives 256 twelve-query blocks. Run [the diagnostic](../../../projects/eeg/lab/unified_cross.py) once on the unmodified primary fit with sampling seed 1042. Each phrase occupies six batches of 32. Sampling draws advance across batches. The diagonal repeats the original questions and some individual clauses recur. Treat these results as a descriptive check within the same dataset. No retraining, model choice, primary score or interval depends on it.
