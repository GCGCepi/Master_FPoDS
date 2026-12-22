# Log

## 1. Decisions 

- **Track 2**, ablating `n_layer` at 1, 3 and 6. Seed **42**, the assignment's (112358 was considered first).
- The write-up and the final question are written by the user, without notes from the assistant.
- Nothing is saved to disk: every execution trains the three models.
- No final-checks cell; the short `assert` lines in the other cells stay.
- The steps table shows several losses (2.2, 2.0, 1.8 and the reference) because the reference loss alone, reached near the end, hides the early differences. They were chosen after seeing the curves.

## 2. Reference results

From the implemented notebook, on Python 3.14.7, NumPy 2.5.3 and a CPU. Repeated executions on that machine gave the same numbers except the times. Another machine or NumPy version may change the last digits, and over 3,000 steps this can change some samples. **These are for comparison, not targets:** if they differ, look for the cause; never adjust the code to match them.

- **Data:** 81 of the first 3,000 names repeat an earlier one. First names: "canal de salgueda", "baga de can cigala", "la vallmajor de buesso".
- **Logits, training versus generation (FR4):** largest difference 4.0e-15, 7.1e-15 and 1.1e-14 for 1, 3 and 6 layers; without the mask 2.0, 4.0 and 5.4.
- **Three-step run of one layer (task 2.1):** losses 5.5421, 5.1996, 4.6482.

| `n_layer` | Parameters | First loss | Final loss | Steps to ref. | Time (s) | Mean length | In file (%) | In training (%) | Distinct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 229,632 | 5.5421 | 1.6744 | 2,744 | 14 | 14.3 | 4 | 2 | 100 |
| 3 | 622,848 | 6.5984 | 1.6363 | 2,716 | 43 | 12.8 | 9 | 2 | 98 |
| 6 | 1,212,672 | 8.6681 | 1.6370 | 2,730 | 84 | 13.1 | 9 | 4 | 100 |

| `n_layer` | Loss 2.2 | Loss 2.0 | Loss 1.8 | Reference, 1.6744 |
| --- | --- | --- | --- | --- |
| 1 | step 332 | step 621 | step 1,745 | step 2,744 |
| 3 | step 489 | step 946 | step 1,746 | step 2,716 |
| 6 | step 613 | step 1,374 | step 1,798 | step 2,730 |

- **First samples:** "la patess", "can gerarmer" (1); "la pissa del perra", "el tromeda" (3); "la cavana", "can ferdo" (6).
- **Whole notebook:** about 190 s.
- The output saved in the *provided* notebook (first loss 13.99, last 1.51) does not match a fresh run here (6.60, 1.41), although code and data are the same. The cause was not identified.

## 3. Changes

- **2026-12-22.** Tasks implemented once in the notebook (all but the final review). The documents were then shortened and rewritten to describe that final version; requirements and tasks were renumbered and the task marks reset, so that the work can be repeated from the provided notebook.
- **2026-12-22.** Tasks 1.1 to 4.1 repeated from the provided notebook; results in section 4. This entry and section 4 were written by the assistant at the user's request.

## 4. Results of the repeated implementation

Same machine and versions as section 2. The whole notebook was run twice from a fresh kernel (217 s and 219 s): the losses, samples and table values were identical, except the times. Every value in section 2 was reproduced, apart from small differences in the times. The outputs of the second run are shown here. The user later ran the notebook again before submitting, so the saved notebook has the same values with slightly different times.

| `n_layer` | Parameters | First loss | Final loss | Steps to ref. | Time (s) | Mean length | In file (%) | In training (%) | Distinct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 229,632 | 5.5421 | 1.6744 | 2,744 | 14 | 14.3 | 4 | 2 | 100 |
| 3 | 622,848 | 6.5984 | 1.6363 | 2,716 | 43 | 12.8 | 9 | 2 | 98 |
| 6 | 1,212,672 | 8.6681 | 1.6370 | 2,730 | 85 | 13.1 | 9 | 4 | 100 |

| `n_layer` | Loss 2.2 | Loss 2.0 | Loss 1.8 | Reference, 1.6744 |
| --- | --- | --- | --- | --- |
| 1 | 332 (2 s) | 621 (3 s) | 1,745 (8 s) | 2,744 (13 s) |
| 3 | 489 (7 s) | 946 (13 s) | 1,746 (25 s) | 2,716 (39 s) |
| 6 | 613 (17 s) | 1,374 (39 s) | 1,798 (51 s) | 2,730 (78 s) |

- **From 1 to 6 layers:** parameters × 5.28, final loss × 0.98, training time × 6.13.
- **Logits, training versus generation (FR4):** same differences as in section 2, with and without the mask.
- **Three-layer run:** its 3,000 losses are identical to those of the provided sanity check (FR5).
- **Provided cells:** code and text unchanged. The sanity-check cell now shows the output of a fresh run (first loss 6.60, last 1.41) instead of the output it came with.
