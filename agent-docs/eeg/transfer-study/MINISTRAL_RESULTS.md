# A second small model learned the query template

We kept the Qwen training conversations and changed the base model to Ministral 3 3B. On the [planned primary comparison](MINISTRAL.md), the tuned model passed **48/48 named synthetic pairs** in one greedy pass. Both untuned controls passed zero pairs. Giving the trained model a complete label list cost three pairs on the same questions.

| Input and model | Named | Visual | Auditory | Motor |
|---|---:|---:|---:|---:|
| Plain, base | 0/48 | 0/24 | 0/24 | 0/12 |
| Plain, base + example | 0/48 | 0/24 | 0/24 | 0/12 |
| Plain, tuned | 48/48 | 24/24 | 0/24 | 0/12 |
| Labels, base | 0/48 | 0/24 | 0/24 | 0/12 |
| Labels, base + example | 0/48 | 0/24 | 0/24 | 0/12 |
| Labels, tuned | 45/48 | 24/24 | 24/24 | 12/12 |

All columns require exact execution on both questions and two hidden tables per question. Visual, auditory and motor also require success on the recorded data. With all labels and an example, the untuned model solved 21 of 48 individual auditory questions. It never got both requests right together. All 72 plain tuned queries for auditory and motor tasks ran, but none returned the required shape. Adding the inventory recovered all 36 pairs.

## How much does this tell us?

This is evidence that another small backbone can learn the same restricted analysis with Halo. We had seen Qwen results on these panels when we designed the comparison. The recorded panels informed the training design. The label list can remove ambiguity. The [literal parser](LABEL_BASELINE.md) recovered all the settings on the named panel with the list. SQL execution verifies a calculation over measurements extracted elsewhere. It cannot demonstrate independent interpretation of EEG. Different decoding prevents a head-to-head ranking against Qwen.

The H200 trainer reported 229.8 seconds for 256 steps at seed 42. The first start failed before training, as described in [the training notes](MINISTRAL.md). In the corrected job the model generated all 1,296 answers on the same GPU after the fit. The grading ran separately in an offline Halo container. The main entry remains the Qwen tool adapter.

[All metrics](results/ministral.json) · [Verify and replay](INDEPENDENT_REPLAY.md)
