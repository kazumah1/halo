# A common test for all four new fits

## Plan before inference

Each follow-up has its own test. To see whether a model can handle the challenges together, run the untuned model, the earlier trial adapter and all four new adapters on identical fresh questions. This test has no effect on training, the original submission, or its evaluation.

An independent AI writer received the parameter schedule and task requirements without seeing training examples, code or outputs. Each of [32 scenarios](../../../projects/eeg/lab/paired_joint_voice.json) has a study description, filtering rules, two subtraction directions with names mentioned in the same order, and one group question. Use both list orders, both directions, and both a per-person and a group report at three decoding seeds. The shared instructions supply formulas. The statistical endpoints are sample variance, standard error, an approximate normal interval and fraction strictly positive. Eight scenarios per endpoint cross mean or peak with voltage or percentage power. Some settings vary together, so test the full task and avoid attributing errors to individual parameters.

The primary outcome requires all eight programs correct at one decoding seed on four synthetic tables including an empty set of complete pairs and a singleton. A correct program must execute to the independently computed answer. The primary comparison is mixed training against balanced training. Report all models, per-person and group results, each seed, and sign errors. Bootstrap by scenario carrying all eight prompts and all three seeds together. Additional comparisons are descriptive. One fit per recipe cannot establish training stability.

[Input fingerprints](../../../projects/eeg/lab/paired_joint_lock.json) · [Scoring](../../../projects/eeg/lab/paired_joint.py)
