# One adapter for the paired EEG tasks

## Decision before evaluating

Seed 42 is the sole primary model. Seed 73 is a replication with independent initialization and shuffle, never a replacement. We train from the pinned Ministral 3B base with Halo. Each run produces one rank-64 LoRA adapter. Inference uses one set of weights throughout with no model selection, new tools, repairs or routing.

[The training generator](../../../projects/eeg/lab/unified_fit.py) combines the previous 1,024 balanced and 1,024 mixed examples with 896 new analysis requests and 128 additional everyday tasks. The new quartets vary sign, list order, study background, signed voltage instructions and label length. Some omit lists. We give priority to the requested subtraction direction in the shared instructions. The total is 2,816 analysis examples and 256 other examples. Validation uses the same 64 held-back prompts as before. No peak percentage power change or peak interval target appears. We keep duplicate practice examples. We use 768 updates, one epoch, a learning rate of 0.00007 and the same frozen base. The [training fingerprints](../../../projects/eeg/lab/unified_lock.json) bind both seeds.

All previous tests are development diagnostics. We designed this recipe after observing those errors, including study labels and subtraction language. Compare the same original, imagery, visual, auditory and general checks, the initial study, fixed-name, language, context and joint tests. Use the original seeds and count every failure. Test generalization on a new panel from a separate writer who has task specifications but no repository or previous examples. Compare both seeds and all four earlier fits. Freeze the panel before generating any answers to it. No fit selection after results.

The audit uses eighths for synthetic signal values throughout, matching the earlier paired study. On a generated audit table with decimal tenths, a mathematically tied peak was positive by a floating-point residual. The positive fraction was 1 instead of 2/3. This remains a limitation for nearly equal floating-point measurements in practice.
