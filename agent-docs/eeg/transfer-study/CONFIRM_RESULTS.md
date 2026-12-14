# What a missed pair means

The [fixed step 256 adapter](MINISTRAL.md) solved **88/96** paired trials on the [new wording](CONFIRM.md). The base solved none. With an example the base solved one. The parser solved **19 of 32 distinct pairs**. We gave all methods the complete label inventory. There were 32 paired requests sampled three times, involving fictional memory, language, feedback and response tasks.

| Method | Seed 1042 | 1043 | 1044 | Correct requests |
|---|---:|---:|---:|---:|
| Untuned | 0/32 | 0/32 | 0/32 | 0/192 |
| Untuned + example | 0/32 | 1/32 | 0/32 | 4/192 |
| Trained | 29/32 | 29/32 | 30/32 | 178/192 |
| Parser, one pass | 19/32 | — | — | 38/64 |

The primary improvement over base was 91.7 percentage points (95% paired bootstrap interval 82.3 to 100). Against the frozen parser it was 32.3 points (15.6 to 50.0). Averaged by pair the trained model beat the parser on 12, lost on one and tied on 19. The parser is deterministic and repeated only to align the denominators in the [report](results/confirm.json). Resampling used the pair as the unit within change type. This is evidence against this parser on these writing styles. It does not rule out better rules or a structured form.

## The smallest error that broke the result

Every one of the 192 trained queries produced the required rows, quality decisions and numerical differences. Fourteen responses to six different questions used the label `unchanged` where the table contract called for `within`. All fourteen matched the reference SQL exactly except for that literal. The eight affected pair trials remain misses. The downstream consumer should reject an unexpected label even when its meaning seems clear.

## Cost to other behaviors

Each row of the first [general screen](results/confirm.json) is 12 prompts sampled three times. Strict instruction following fell from 18 to 12 correct out of 36. Arithmetic changed from 4 to 5, knowledge stayed at 27 and simulated tool argument accuracy rose from 0 to 21. Four base tool responses reached the token cap. This was argument text, with no actual tool execution.

After seeing that loss we [froze another screen](INSTRUCTIONS.md) on 48 independently written instructions. Across three passes the base scored 90 of 144 and the adapter scored 88. Exact extraction rose from 30 to 36, formatting rose from 27 to 30, filtering fell from 18 to 12 and ordering fell from 15 to 10. Five prompts improved and five worsened. The [interval](results/instructions.json) for the difference spans −12.5 to +10.4 percentage points. The second screen leaves uncertainty about general instruction following. We would activate the adapter selectively for the supported query family.

## Scope and replay

The language writers had no prior prompts or results. They were AI agents working to a specification. All training inputs and the new test tables are synthetic. We reused the same SQL pattern, never selected weights on the test and did not change the grade after inspecting errors. Those choices limit the claim to mapping requests onto one calculation. The [overlap audit](confirm-audit.json) checks questions, full protocols and answers against both training sets, their validation splits and two previous evaluation panels.

The three-seed study and follow-up screen used one prepaid H200 each in separate jobs. The observed Hugging Face balance fell by about $0.50 across these two jobs. The commands for the separate Ministral submission use its own model repository and are documented on that branch. To regrade the three-seed archive from the checkout root, run `python -m projects.eeg.lab.ministral_judge --answers /path/to/answers.jsonl`. The scorer runs offline inside Docker. Keep generated SQL away from live databases.
