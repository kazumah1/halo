# Can the system handle different writing styles?

A [literal parser](LABEL_BASELINE.md) recovered every slot in our previously generated named requests. We therefore commissioned a new comparison after reading the earlier results. We kept the parser, both query adapters and the worked example fixed. No extra training or example selection.

Three separate AI coding agents each authored 16 pairs of synthetic requests. They received the SQL task specification and structural requirements without the previous conversation, models, earlier test cases, parser implementation or observed failures. They wrote field notes, lab messages and formal methods instructions. No human researchers supplied these messages. Each author knew the four edit types and used them equally often. The authors shared the same underlying AI system. The 48 pairs are an intervention on wording, not independent samples from actual labs.

## Fixed comparison before inference

Every arm receives the entire sorted inventory, including distractors. Compare untuned, untuned with the same example, first query adapter and varied query adapter. The deterministic comparator fills the trusted SQL template using only the fields its original rules recovered. No result when the parser abstains. Score all five with the same [hidden table checks](PROGRAM_SCORE.md). A correct pair requires exact execution for both requests on both unseen tables per request. Use seeds 1042–1044 for models. The parser runs once per question. Its result is repeated in the report to match denominators. Count one independent comparison per pair, never three independent parser runs.

The primary comparison is varied versus the frozen parser across all 48 pairs. Report first adapter versus parser, both untuned controls, and each writing style even when models regress. Bootstrap by pair within edit type as before. The intervals condition on these three writing styles. A better engineered parser could improve on the particular rules we tested. No result in this study establishes a general preference for language models over rules.

All recordings here are simulated tables. Live inference uses a protected server. The [study code](../../../projects/eeg/lab/notes_study.py) verifies the prompt, parser and generation settings. The prior test informed this design and the request authors were AI agents. Keep these results separate from the earlier developmental comparisons.

[Results and failure analysis](NOTES_RESULTS.md) · [Replay the study](INDEPENDENT_REPLAY.md)
